"""Regression tests for CUA-RL 16/24-desktop infra, Turn-PPO, and GRPO fixes."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ais_distributed_rl as dist_rl
import ais_vm_check as vm_check

ROOT = dist_rl.ROOT


class DesktopAllocationTests(unittest.TestCase):
    def test_total_desktops_offloads_rank0_by_default(self):
        env16 = {'CUA_RL_TOTAL_DESKTOPS': '16'}
        layout16 = [dist_rl.desktop_allocation(r, 8, env16) for r in range(8)]
        self.assertEqual(layout16, [0, 3, 3, 2, 2, 2, 2, 2])
        self.assertEqual(dist_rl.total_desktop_slots(8, env16), 16)

        env24 = {'CUA_RL_TOTAL_DESKTOPS': '24'}
        layout24 = [dist_rl.desktop_allocation(r, 8, env24) for r in range(8)]
        self.assertEqual(layout24, [0, 4, 4, 4, 3, 3, 3, 3])
        self.assertEqual(dist_rl.total_desktop_slots(8, env24), 24)

        env_explicit = {'CUA_RL_TOTAL_DESKTOPS': '24', 'CUA_RL_RANK0_DESKTOPS': '3'}
        layout_explicit = [dist_rl.desktop_allocation(r, 8, env_explicit) for r in range(8)]
        self.assertEqual(layout_explicit, [3, 3, 3, 3, 3, 3, 3, 3])

        env_small = {'CUA_RL_TOTAL_DESKTOPS': '3'}
        layout_small = [dist_rl.desktop_allocation(r, 8, env_small) for r in range(8)]
        self.assertEqual(layout_small, [0, 1, 1, 1, 0, 0, 0, 0])

    def test_legacy_per_rank_and_single_host_modes(self):
        self.assertEqual([dist_rl.desktop_allocation(r, 8, {}) for r in range(8)], [2] * 8)
        self.assertEqual(dist_rl.total_desktop_slots(8, {}), 16)

        env_r0 = {'CUA_RL_DESKTOPS_PER_RANK': '3', 'CUA_RL_RANK0_DESKTOPS': '0'}
        self.assertEqual([dist_rl.desktop_allocation(r, 8, env_r0) for r in range(8)], [0, 3, 3, 3, 3, 3, 3, 3])
        self.assertEqual(dist_rl.total_desktop_slots(8, env_r0), 21)

        self.assertEqual(dist_rl.desktop_allocation(0, 1, {'CUA_RL_TOTAL_DESKTOPS': '16'}), 16)
        self.assertEqual(dist_rl.total_desktop_slots(1, {'CUA_RL_TOTAL_DESKTOPS': '24'}), 24)

    def test_invalid_desktop_allocations_raise(self):
        for env in (
            {'CUA_RL_TOTAL_DESKTOPS': '0'},
            {'CUA_RL_TOTAL_DESKTOPS': '257'},
            {'CUA_RL_TOTAL_DESKTOPS': '4', 'CUA_RL_RANK0_DESKTOPS': '5'},
            {'CUA_RL_DESKTOPS_PER_RANK': '0'},
            {'CUA_RL_DESKTOPS_PER_RANK': '33'},
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                dist_rl.desktop_allocation(0, 8, env)
        with self.assertRaises(ValueError):
            dist_rl.desktop_allocation(0, 1, {'CUA_RL_TOTAL_DESKTOPS': '33'})
        with self.assertRaises(ValueError):
            dist_rl.desktop_allocation(8, 8, {})

    def test_supervise_24_desktop_and_sparse_layouts(self):
        popen = subprocess.Popen
        for total, expected_concurrencies in (
            ('24', {0: 0, 1: 4, 2: 4, 3: 4, 4: 3, 5: 3, 6: 3, 7: 3}),
            ('3', {0: 0, 1: 1, 2: 1, 3: 1}),
        ):
            with self.subTest(total=total), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                states = [{'rank': i, 'runtime': {'ip': '127.0.0.1'}} for i in range(8)]
                info = dict(run=directory, address='127.0.0.1:12345', participants=states)
                seen_desktop = {}
                lock = threading.Lock()
                controller = 'http://127.0.0.1:18520/api'

                def spawn(command, **kwargs):
                    if 'ray.scripts.scripts' in command:
                        substitute = ['sleep', '100']
                    elif '--verify' in command:
                        dist_rl.save(root / 'head.json', {})
                        dist_rl.save(root / 'placement.json', {})
                        substitute = [sys.executable, '-c', 'pass']
                    elif 'rl-desktop' in command:
                        conc = int(command[command.index('--concurrency') + 1])
                        target = Path(command[command.index('--ready-file') + 1])
                        rank_id = int(target.parent.name.split('-')[1])
                        if rank_id == 0:
                            self.assertNotIn('--controller-url', command)
                        else:
                            self.assertEqual(command[command.index('--controller-url') + 1], controller)
                        with lock:
                            seen_desktop[rank_id] = conc
                        dist_rl.save(target, {'controller': controller})
                        substitute = ['sleep', '100']
                    else:
                        self.assertIn('--ais-pilot', command)
                        substitute = [sys.executable, '-c', 'pass']
                    return popen(substitute, **kwargs)

                env_override = {'CUA_CONTROLLER_URL': '', 'CUA_RL_TOTAL_DESKTOPS': total}
                with patch.dict(os.environ, env_override), \
                        patch.object(dist_rl, 'HEARTBEAT_INTERVAL', 0.2), \
                        patch.object(dist_rl.subprocess, 'Popen', side_effect=spawn), \
                        ThreadPoolExecutor(8) as pool:
                    futures = []
                    for rank in range(8):
                        local = root / f'local-{rank}'
                        local.mkdir()
                        futures.append(pool.submit(dist_rl.supervise, info, rank, local, []))
                    errors = [f.exception(timeout=25) for f in futures]
                self.assertEqual(errors, [None] * 8)
                self.assertEqual(seen_desktop, expected_concurrencies)
                self.assertEqual(sum(seen_desktop.values()), int(total))


class ScratchAndRayTests(unittest.TestCase):
    def test_ray_command_object_store_default_and_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('CUA_RL_OBJECT_STORE_GB', None)
            cmd = dist_rl.ray_command(0, '127.0.0.1', '127.0.0.1:6379', '/tmp/ray-test')
            self.assertEqual(cmd[cmd.index('--object-store-memory') + 1], str(4 * 1024**3))
        with patch.dict(os.environ, {'CUA_RL_OBJECT_STORE_GB': '6'}):
            cmd = dist_rl.ray_command(1, '127.0.0.1', '127.0.0.1:6379', '/tmp/ray-test')
            self.assertEqual(cmd[cmd.index('--object-store-memory') + 1], str(6 * 1024**3))

    def test_scratch_root_override_and_tmpfs_avoidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            override = str(Path(tmp) / 'custom-scratch')
            with patch.dict(os.environ, {'CUA_SCRATCH_DIR': override}):
                chosen = vm_check.scratch_root('vm')
                self.assertEqual(chosen, str(Path(override).resolve()))
                self.assertTrue(Path(chosen).is_dir())

        def fake_fstype(path):
            return 'tmpfs' if str(path) == '/tmp' else 'ext4'

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(vm_check, 'ROOT', Path(tmp)), \
                patch.dict(os.environ, {'CUA_SCRATCH_DIR': ''}), \
                patch.object(vm_check, '_mount_fstype', side_effect=fake_fstype):
            chosen = vm_check.scratch_root('vm')
            self.assertIsNotNone(chosen)
            self.assertNotEqual(chosen, '/tmp')
            # Verify fallback when system paths are unavailable or tmpfs.
            with patch.object(vm_check, '_mount_fstype', side_effect=lambda p: 'ext4' if str(p).startswith(tmp) else 'tmpfs'):
                fallback = vm_check.scratch_root('vm')
                self.assertEqual(fallback, str(Path(tmp) / 'runs/scratch'))
                self.assertTrue(Path(fallback).is_dir())

        with patch.dict(os.environ, {'CUA_SCRATCH_DIR': ''}), \
                patch.object(vm_check, '_mount_fstype', return_value='ext4'):
            self.assertIsNone(vm_check.scratch_root('vm'))


class ConfigAndCliTests(unittest.TestCase):
    def test_config_values_prevent_oom_and_truncation(self):
        worker_yaml = (ROOT / 'configs/osworld-pilot-worker.yaml').read_text()
        self.assertRegex(worker_yaml, r'(?m)^\s*vm_ram:\s*4\s*$')

        verl_yaml = (ROOT / 'configs/verl-osworld-ppo.yaml').read_text()
        self.assertRegex(verl_yaml, r'(?m)^\s*max_prompt_length:\s*14336\s*$')
        self.assertRegex(verl_yaml, r'(?m)^\s*max_response_length:\s*12288\s*$')
        self.assertRegex(verl_yaml, r'(?m)^\s*max_model_len:\s*28672\s*$')
        self.assertRegex(verl_yaml, r'(?m)^\s*max_num_batched_tokens:\s*4096\s*$')
        self.assertRegex(verl_yaml, r'(?m)^\s*freeze_vision_tower:\s*true\s*$')

    def test_cli_validation_guards(self):
        for argv, expected_err in (
            (['--algorithm', 'turn-ppo', '--backend', 'agentrl', '--plan'], 'Turn-PPO requires the verl backend'),
            (['--algorithm', 'grpo', '--backend', 'agentrl', '--smoke', '--plan'], '--smoke is available'),
            (['--algorithm', 'grpo', '--backend', 'agentrl', '--timing-trial', '--plan'], '--timing-trial requires'),
        ):
            with self.subTest(argv=argv):
                proc = subprocess.run(
                    [sys.executable, str(ROOT / 'scripts/ais_reviewed_grpo.py'), *argv],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(expected_err, proc.stderr)

        proc = subprocess.run(
            [sys.executable, str(ROOT / 'scripts/ais_desktop_service.py'),
             '--concurrency', '0', '--controller-url', 'http://127.0.0.1:18520/api'],
            capture_output=True, text=True,
        )
        # On stdlib-only hosts yaml import happens inside main() before argparse; check error if yaml installed.
        if importlib.util.find_spec('yaml'):
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn('controller-only mode', proc.stderr)

    def test_visual_compaction_and_text_trimming_helpers(self):
        import ast
        import copy

        tree = ast.parse((ROOT / 'scripts/verl_osworld_loop.py').read_text())
        ns = {'copy': copy}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in (
                '_is_image_block', '_count_image_blocks', 'compact_history', '_trim_oldest_text_message'
            ):
                exec(compile(ast.Module([node], []), 'verl_osworld_loop.py', 'exec'), ns)

        msgs = [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'task'}, {'type': 'image'}]},
        ]
        imgs, blobs = ['img0'], [b'0']
        for turn in range(1, 11):
            msgs.append({'role': 'assistant', 'content': f'act {turn}'})
            msgs.append({'role': 'tool', 'content': [{'type': 'image'}]})
            imgs.append(f'img{turn}')
            blobs.append(f'{turn}'.encode())

        compacted, kept_imgs, kept_blobs = ns['compact_history'](msgs, imgs, blobs, 5)
        self.assertEqual(kept_imgs, ['img6', 'img7', 'img8', 'img9', 'img10'])
        self.assertEqual(kept_blobs, [b'6', b'7', b'8', b'9', b'10'])
        self.assertEqual(ns['_count_image_blocks'](compacted), 5)
        self.assertEqual(compacted[1]['content'], [{'type': 'text', 'text': 'task'}])
        self.assertEqual(compacted[3]['content'], [{'type': 'text', 'text': ''}])
        self.assertEqual(sum(1 for m in compacted if m['role'] == 'assistant'), 10)

        trimmed = 0
        while ns['_trim_oldest_text_message'](compacted, 2):
            trimmed += 1
        self.assertEqual(trimmed, 15)
        self.assertEqual(ns['_count_image_blocks'](compacted), 5)
        self.assertEqual(compacted[0]['role'], 'system')
        self.assertEqual(compacted[1]['role'], 'user')


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('numpy'),
                     'requires torch and numpy')
class EpisodeGrpoTests(unittest.TestCase):
    def test_wrap_agentrl_episode_grpo_eliminates_segment_count_bias(self):
        import torch
        from episode_grpo import wrap_agentrl_episode_grpo

        # Simulate upstream AgentRL GRPO compute_advantage (computes mean/std across segments).
        def upstream_grpo(data, *args, **kwargs):
            by_group = {}
            for i, item in enumerate(data):
                by_group.setdefault(item['group_id'], []).append((i, item['reward']))
            outs = [None] * len(data)
            for entries in by_group.values():
                rewards = torch.tensor([r for _, r in entries], dtype=torch.float32)
                mean = rewards.mean()
                std = rewards.std(unbiased=True) + 1e-6
                for idx, r in entries:
                    mask = data[idx]['loss_mask'].float()
                    adv = ((r - mean) / std).item()
                    outs[idx] = {'advantages': mask * adv, 'returns': mask * r}
            return outs

        # Prompt group has 2 episodes: ep_fail (5 segments, reward=0.0) and ep_win (1 segment, reward=1.0).
        data = [
            {'uid': 'ep_fail', 'group_id': 'p0', 'reward': 0.0, 'loss_mask': torch.tensor([[0, 1, 1]])}
            for _ in range(5)
        ] + [
            {'uid': 'ep_win', 'group_id': 'p0', 'reward': 1.0, 'loss_mask': torch.tensor([[0, 1]])}
        ]

        # Biased upstream gives mean = 1/6 (skewed by 5 segments!)
        biased = upstream_grpo(data, adv_estimator='grpo')
        self.assertNotAlmostEqual(
            abs(biased[0]['advantages'][0, 1].item()),
            abs(biased[-1]['advantages'][0, 1].item()),
            places=2,
        )

        # Fixed wrapper gives exact symmetric episode-level ±1/sqrt(2) across all segments.
        fixed = wrap_agentrl_episode_grpo(upstream_grpo)(data, adv_estimator='grpo')
        self.assertEqual(len(fixed), 6)
        fail_vals = [entry['advantages'][0, 1].item() for entry in fixed[:5]]
        win_val = fixed[5]['advantages'][0, 1].item()
        for val in fail_vals:
            self.assertAlmostEqual(val, -win_val, places=5)
            self.assertEqual(fixed[0]['advantages'][0, 0].item(), 0.0)
        self.assertAlmostEqual(win_val, 0.5 / (torch.tensor([0.0, 1.0]).std(unbiased=True).item() + 1e-6), places=5)

    def test_verl_compute_episode_grpo_advantage_multisegment_padding_and_zero_var(self):
        import numpy as np
        import torch
        from episode_grpo import compute_episode_grpo_advantage

        # Group g0: epA (2 segments, reward=1.0), epB (1 segment, reward=0.0)
        # Group g1: epC (1 segment, reward=0.0), epD (1 segment, reward=0.0) -> zero variance
        # Row 5: DP padding row
        batch = {
            'response_mask': torch.tensor([
                [1, 1, 0],  # epA seg 0
                [1, 0, 0],  # epA seg 1
                [1, 1, 1],  # epB seg 0
                [1, 0, 0],  # epC seg 0
                [1, 0, 0],  # epD seg 0
                [0, 0, 0],  # pad
            ]),
            'token_level_rewards': torch.tensor([
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
                [0., 0., 0.],
            ]),
        }
        non_tensor = {
            'uid': np.array(['g0', 'g0', 'g0', 'g1', 'g1', '__pad'], dtype=object),
            'cua_episode_uid': np.array(['epA', 'epA', 'epB', 'epC', 'epD', '__pad_0'], dtype=object),
            'cua_episode_reward': np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            'cua_is_padding': np.array([False, False, False, False, False, True], dtype=bool),
        }
        data = SimpleNamespace(batch=batch, non_tensor_batch=non_tensor, meta_info={})
        compute_episode_grpo_advantage(data, 'episode_grpo', norm_adv_by_std_in_grpo=True)

        std = torch.tensor([1.0, 0.0]).std(unbiased=True).item()
        pos = 0.5 / (std + 1e-6)
        torch.testing.assert_close(batch['advantages'][0], torch.tensor([pos, pos, 0.0]))
        torch.testing.assert_close(batch['advantages'][1], torch.tensor([pos, 0.0, 0.0]))
        torch.testing.assert_close(batch['advantages'][2], torch.tensor([-pos, -pos, -pos]))
        torch.testing.assert_close(batch['advantages'][3], torch.zeros(3))
        torch.testing.assert_close(batch['advantages'][4], torch.zeros(3))
        torch.testing.assert_close(batch['advantages'][5], torch.zeros(3))
        self.assertAlmostEqual(data.meta_info['cua_grpo_zero_var_group_frac'], 0.5, places=6)


@unittest.skipUnless(importlib.util.find_spec('yaml'), 'requires PyYAML')
class RecipeAndPlanTests(unittest.TestCase):
    def test_verl_recipes_for_ppo_turn_ppo_and_grpo(self):
        import ais_verl_ppo

        turn = ais_verl_ppo.recipe(195, smoke=False, algorithm='turn-ppo')
        self.assertEqual(turn['algorithm']['adv_estimator'], 'turn_gae')
        self.assertAlmostEqual(turn['algorithm']['lam'], 0.95)
        self.assertTrue(turn['critic']['enable'])
        self.assertTrue(turn['actor_rollout_ref']['actor']['freeze_vision_tower'])
        self.assertEqual(turn['data']['max_prompt_length'], 14336)

        grpo = ais_verl_ppo.recipe(195, smoke=False, algorithm='grpo')
        self.assertFalse(grpo['critic']['enable'])
        self.assertEqual(grpo['algorithm']['adv_estimator'], 'episode_grpo')
        self.assertAlmostEqual(grpo['actor_rollout_ref']['actor']['clip_ratio_low'], 0.2)
        self.assertAlmostEqual(grpo['actor_rollout_ref']['actor']['clip_ratio_high'], 0.28)
        self.assertEqual(grpo['actor_rollout_ref']['actor']['ppo_epochs'], 1)
        self.assertTrue(grpo['actor_rollout_ref']['actor']['freeze_vision_tower'])

        with patch.dict(os.environ, {'WORLD_SIZE': '8', 'CUA_RL_TOTAL_DESKTOPS': '24', 'CUA_RL_RANK0_DESKTOPS': '0'}):
            p_turn = ais_verl_ppo.plan(195, False, algorithm='turn-ppo')
            self.assertEqual(p_turn['desktop_slots'], 24)
            self.assertEqual(p_turn['desktops_per_rank_layout'], [0, 4, 4, 4, 3, 3, 3, 3])
            self.assertTrue(p_turn['lazy_pixel_values'])
            self.assertTrue(p_turn['actor_freeze_vision_tower'])
            p_grpo = ais_verl_ppo.plan(195, False, algorithm='grpo')
            self.assertIsNone(p_grpo['critic'])
            self.assertEqual(p_grpo['advantage'], 'episode_grpo')


if __name__ == '__main__':
    unittest.main()
