"""Exercise the native verl rollout contract with the released tokenizer and recorded screenshots."""
import base64
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(importlib.util.find_spec('verl'), 'requires the AIS verl overlay')
class DesktopDispatchTests(unittest.IsolatedAsyncioTestCase):
    def test_job_config_loads_desktop_manager(self):
        from ais_verl_ppo import compose_config
        from verl.utils.import_utils import load_class_from_fqn
        from verl_osworld_trainer import OSWorldAgentLoopManager

        with TemporaryDirectory() as tmp:
            model = ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'
            cfg = compose_config([str(i) for i in range(16)], Path(tmp), model, 'http://localhost', 8, 1, 16, False)
            agent = cfg.actor_rollout_ref.rollout.agent
            self.assertIs(load_class_from_fqn(agent.agent_loop_manager_class), OSWorldAgentLoopManager)
            self.assertEqual(agent.num_workers, 8)
            self.assertTrue(cfg.actor_rollout_ref.actor.freeze_vision_tower)
            self.assertEqual(cfg.data.max_prompt_length, 14336)

    def test_compose_config_turn_ppo_and_grpo(self):
        from ais_verl_ppo import compose_config
        from omegaconf.errors import ConfigAttributeError
        from verl.utils.config import omega_conf_to_dataclass
        from vllm.config import CompilationConfig, MultiModalConfig
        import yaml

        model = ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'
        with TemporaryDirectory() as tmp:
            turn_cfg = compose_config([str(i) for i in range(16)], Path(tmp), model, 'http://localhost', 8, 1, 24, False,
                                      algorithm='turn-ppo')
            self.assertEqual(turn_cfg.algorithm.adv_estimator, 'turn_gae')
            self.assertAlmostEqual(turn_cfg.algorithm.lam, 0.95)
            self.assertTrue(turn_cfg.critic.enable)
            self.assertFalse(turn_cfg.algorithm.rollout_correction.bypass_mode)
            agent = yaml.safe_load((Path(tmp) / 'agent.yaml').read_text())[0]
            self.assertEqual(agent['images_to_keep'], 5)
            self.assertEqual(agent['min_removal_threshold'], 5)
            self.assertEqual(agent['concurrency'], 3)
            self.assertTrue(agent['global_dispatch'])
            self.assertEqual(agent['global_slots'], 24)
        with TemporaryDirectory() as tmp:
            grpo_cfg = compose_config([str(i) for i in range(16)], Path(tmp), model, 'http://localhost', 8, 1, 16, False,
                                      algorithm='grpo')
            self.assertFalse(grpo_cfg.critic.enable)
            self.assertEqual(grpo_cfg.algorithm.adv_estimator, 'episode_grpo')
            self.assertTrue(grpo_cfg.algorithm.rollout_correction.bypass_mode)
            self.assertTrue(grpo_cfg.actor_rollout_ref.rollout.calculate_log_probs)
            self.assertEqual(grpo_cfg.actor_rollout_ref.rollout.logprobs_mode, 'processed_logprobs')
            actor = omega_conf_to_dataclass(grpo_cfg.actor_rollout_ref.actor)
            self.assertEqual((actor.policy_loss.loss_mode, actor.loss_agg_mode), ('vanilla', 'token-mean'))
            self.assertTrue(actor.use_kl_loss)
            self.assertAlmostEqual(actor.kl_loss_coef, 1e-4)
            self.assertFalse(actor.calculate_entropy)
            self.assertAlmostEqual(grpo_cfg.actor_rollout_ref.actor.clip_ratio_high, 0.28)
            self.assertEqual(grpo_cfg.actor_rollout_ref.actor.ppo_epochs, 1)
            self.assertTrue(grpo_cfg.actor_rollout_ref.actor.freeze_vision_tower)
            self.assertTrue(grpo_cfg.actor_rollout_ref.actor.use_dynamic_bsz)
            self.assertAlmostEqual(grpo_cfg.actor_rollout_ref.rollout.gpu_memory_utilization, 0.72)
            self.assertEqual(grpo_cfg.trainer.resume_mode, 'auto')
            rollout = omega_conf_to_dataclass(grpo_cfg.actor_rollout_ref.rollout)
            options = rollout.engine_kwargs['vllm']
            mm = MultiModalConfig(limit_per_prompt={'image': rollout.limit_images},
                                  mm_processor_cache_gb=options['mm_processor_cache_gb'])
            self.assertEqual(mm.get_limit_per_prompt('image'), 12)
            self.assertEqual(mm.mm_processor_cache_gb, 2)
            graphs = CompilationConfig(**options['compilation_config'])
            self.assertEqual(graphs.cudagraph_capture_sizes, [1, 2, 4, 8])
            self.assertEqual(graphs.cudagraph_mode.name, 'FULL_AND_PIECEWISE')
            with self.assertRaises(ConfigAttributeError):
                grpo_cfg.actor_rollout_ref.rollout.limit_imagess = 12

    async def test_dynamic_global_pool_work_steals_and_restores_order(self):
        import asyncio
        import numpy as np
        import torch
        from verl import DataProto
        from verl_osworld_trainer import OSWorldAgentLoopManager

        manager = object.__new__(OSWorldAgentLoopManager)
        manager.rollout_config = SimpleNamespace(trace=SimpleNamespace(backend=None), n=4)
        manager.global_slots = 4
        dispatched_order = []
        active = 0
        peak_active = 0

        async def generate(chunk):
            nonlocal active, peak_active
            self.assertEqual(len(chunk), 1)
            row_id = int(chunk.batch['prompts'].item())
            dispatched_order.append(row_id)
            active += 1
            peak_active = max(peak_active, active)
            try:
                # Row 0 is a straggler; other rows finish quickly and must steal slots without stalling.
                await asyncio.sleep(0.05 if row_id == 0 else 0.005)
            finally:
                active -= 1
            metrics = [dict(generate_sequences=1.0, tool_calls=2.0, compute_score=0.0, num_preempted=0)]
            return DataProto.from_dict(
                tensors={'prompts': chunk.batch['prompts'], 'rewards': 3 * chunk.batch['prompts']},
                non_tensors={'uid': chunk.non_tensor_batch['uid']},
                meta_info={'metrics': metrics},
            )

        manager.agent_loop_workers = [SimpleNamespace(generate_sequences=SimpleNamespace(remote=generate))
                                      for _ in range(4)]
        size = 12  # 3 prompts x 4 rollouts
        ids = torch.arange(size).unsqueeze(1)
        uids = np.array([f'task-{i // 4}' for i in range(size)], dtype=object)
        prompts = DataProto.from_dict(tensors={'prompts': ids}, non_tensors={'uid': uids},
                                      meta_info={'validate': False})
        output = await manager.generate_sequences(prompts)
        self.assertLessEqual(peak_active, 4)
        # First 3 dispatched items must span all 3 distinct prompts (striped across n=4: 0, 4, 8, 1, ...).
        self.assertEqual(dispatched_order[:4], [0, 4, 8, 1])
        # Exact original order restored.
        torch.testing.assert_close(output.batch['rewards'], 3 * ids)
        np.testing.assert_array_equal(output.non_tensor_batch['uid'], uids)
        self.assertIn('agent_loop/dispatch_wall_seconds', output.meta_info['timing'])
        self.assertEqual(output.meta_info['timing']['agent_loop/global_slots'], 4.0)

    def test_scalecua_driver_denominator_and_worker_gradients(self):
        import torch
        from ais_verl_ppo import compose_config
        from verl import DataProto
        from verl.trainer.ppo import rollout_corr_helper
        from verl.trainer.ppo.core_algos import get_policy_loss_fn
        from verl.utils import tensordict_utils as tu
        from verl.utils.config import omega_conf_to_dataclass
        from verl.workers.utils.losses import ppo_loss
        from verl_osworld_trainer import OSWorldGrpoTaskRunner, OSWorldTaskRunner

        model = ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'
        with TemporaryDirectory() as tmp:
            cfg = compose_config(list('abcd'), Path(tmp), model, 'http://localhost', 8, 1, 16, True, algorithm='grpo')
        # Actor workers snapshot their config before the driver receives its first batch.
        actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]], dtype=torch.bool)
        rollout = torch.full(mask.shape, -4.0)
        advantages = torch.tensor([[1., 1., 1., 0.], [-1., -1., -1., 0.]])
        batch = DataProto.from_dict(tensors={'response_mask': mask, 'rollout_log_probs': rollout})
        original_hook = rollout_corr_helper.apply_bypass_mode

        def fit(_runner, config):
            corr = config.algorithm.rollout_correction
            policy = config.actor_rollout_ref.actor.policy_loss
            rollout_corr_helper.apply_bypass_mode(batch, corr, policy)
            self.assertIs(batch.batch['old_log_probs'], batch.batch['rollout_log_probs'])
            self.assertEqual(policy.loss_mode, actor.policy_loss.loss_mode)
            missing = DataProto.from_dict(tensors={'response_mask': mask})
            with self.assertRaisesRegex(ValueError, 'requires rollout_log_probs'):
                rollout_corr_helper.apply_bypass_mode(missing, corr, policy)

        with patch.object(OSWorldTaskRunner, 'run', fit):
            OSWorldGrpoTaskRunner().run(cfg)
        self.assertIs(rollout_corr_helper.apply_bypass_mode, original_hook)

        actor.global_batch_info.update(batch_num_tokens=int(mask.sum()), dp_size=1)
        loss_fn = get_policy_loss_fn(actor.policy_loss.loss_mode)
        ratios = torch.tensor([[0.7, 1.1, 1.5, 1.], [0.6, 1.2, 4., 1.]])
        current = (rollout + ratios.log()).requires_grad_()
        batch.batch.update({
            'prompts': torch.zeros(2, 1, dtype=torch.long),
            'responses': torch.zeros(2, 4, dtype=torch.long),
            'attention_mask': torch.ones(2, 5, dtype=torch.long),
            'advantages': advantages, 'ref_log_prob': current.detach(),
        })
        worker_input = batch.to_tensordict()
        tu.assign_non_tensor(worker_input, dp_size=1, batch_num_tokens=int(mask.sum()), global_batch_size=len(batch))
        # Each prompt is one token. The final logit in each sequence has no sampled successor.
        logits_for_sampled_ids = torch.nn.functional.pad(current, (0, 1)).flatten()
        loss, _ = ppo_loss(actor, {'log_probs': logits_for_sampled_ids}, worker_input)
        # Positive A takes min(r, 1.28); negative A takes max(r, 0.8) capped at 3.
        self.assertAlmostEqual(loss.item(), -(0.7 + 1.1 + 1.28 - 0.8 - 1.2 - 3.) / 6, places=6)
        loss.backward()
        torch.testing.assert_close(current.grad, torch.tensor([[-0.7, -1.1, 0., 0.], [0., 1.2, 0., 0.]]) / 6)
        empty = torch.zeros_like(mask)
        pad_loss, metrics = loss_fn(rollout, current, advantages, empty, config=actor)
        self.assertEqual(pad_loss.item(), 0.)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertFalse(torch.autograd.grad(pad_loss, current)[0].any())

    async def test_failed_batch_stops_dispatch_and_cancels_inflight_rollouts(self):
        import asyncio
        import torch
        from verl import DataProto
        from verl_osworld_trainer import OSWorldAgentLoopManager

        manager = object.__new__(OSWorldAgentLoopManager)
        manager.rollout_config = SimpleNamespace(n=1)
        started = []
        other_started = asyncio.Event()
        other_cancelled = asyncio.Event()

        async def generate(chunk):
            idx = int(chunk.batch['prompts'].item())
            started.append(idx)
            if idx == 0:
                await other_started.wait()
                raise RuntimeError('failed episode')
            other_started.set()
            try:
                await asyncio.Future()
            finally:
                other_cancelled.set()

        manager.agent_loop_workers = [SimpleNamespace(generate_sequences=SimpleNamespace(remote=generate))]
        prompts = DataProto.from_dict(tensors={'prompts': torch.arange(8).view(-1, 1)})
        with self.assertRaisesRegex(RuntimeError, 'failed episode'):
            await manager._generate_dynamic_pool(prompts, 2)
        self.assertEqual(started, [0, 1])
        self.assertTrue(other_cancelled.is_set())

    async def test_dispatch_and_restore_training_rows(self):
        import numpy as np
        import torch
        from verl import DataProto
        from verl_osworld_trainer import OSWorldAgentLoopManager

        manager = object.__new__(OSWorldAgentLoopManager)
        for size, validate, trace in ((128, False, None), (16, False, None),
                                     (8, False, None), (16, True, None), (16, False, 'mlflow')):
            with self.subTest(size=size, validate=validate, trace=trace):
                received = []

                async def generate(chunk):
                    ids = chunk.batch['prompts']
                    received.append(ids.flatten().tolist())
                    metrics = [dict(generate_sequences=1, tool_calls=2, compute_score=0, num_preempted=0)
                               for _ in range(len(chunk))]
                    return DataProto.from_dict(tensors={'prompts': ids, 'rewards': 2 * ids},
                                               non_tensors={'uid': chunk.non_tensor_batch['uid']},
                                               meta_info={'metrics': metrics})

                manager.rollout_config = SimpleNamespace(trace=SimpleNamespace(backend=trace))
                manager.agent_loop_workers = [SimpleNamespace(generate_sequences=SimpleNamespace(remote=generate))
                                              for _ in range(8)]
                ids = torch.arange(size).unsqueeze(1)
                uids = np.array([f'task-{i // 8}' for i in range(size)], dtype=object)
                prompts = DataProto.from_dict(tensors={'prompts': ids}, non_tensors={'uid': uids},
                                              meta_info={'validate': validate})
                output = await manager.generate_sequences(prompts)
                rows = np.arange(size)
                expected = rows.reshape(8, -1) if validate or trace else rows.reshape(-1, 8).T
                self.assertEqual(received, expected.tolist())
                torch.testing.assert_close(output.batch['rewards'], 2 * ids)
                np.testing.assert_array_equal(output.non_tensor_batch['uid'], uids)
                torch.testing.assert_close(prompts.batch['prompts'], ids)
                self.assertIn('agent_loop/tool_calls/mean', output.meta_info['timing'])


@unittest.skipUnless(importlib.util.find_spec('verl'), 'requires the AIS verl overlay')
class VerlDesktopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from omegaconf import OmegaConf
        from verl.utils import hf_processor
        from verl_osworld_loop import OSWorldAgentLoop

        self.processor = hf_processor(str(ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'))
        config = OmegaConf.create({'actor_rollout_ref': {'rollout': {'prompt_length': 4096, 'response_length': 12288}}})
        OSWorldAgentLoop.slots = None
        self.server = AsyncMock()
        self.loop = OSWorldAgentLoop(SimpleNamespace(config=config), self.server, self.processor.tokenizer,
                                    self.processor, None, SimpleNamespace(config={}), controller='http://fixture',
                                    task_name='osworld-pilot', task_kwargs={'max_rounds': 3}, concurrency=1)

    @staticmethod
    def message(filename, role):
        img = ROOT / 'case/2026-11-28/calc-freeze/frames' / filename
        url = 'data:image/webp;base64,' + base64.b64encode(img.read_bytes()).decode()
        return {'role': role, 'content': [{'type': 'text', 'text': 'Freeze row one.'},
                                         {'type': 'image_url', 'image_url': {'url': url}}]}

    async def run_fixture(self, observations):
        tokenizer = self.processor.tokenizer
        ids = tokenizer.encode('Click on the row.', add_special_tokens=False) + [tokenizer.eos_token_id]
        probs = [-float(1 + token_id % 13) for token_id in ids]
        self.server.generate.return_value = SimpleNamespace(token_ids=ids, log_probs=probs, stop_reason='completed')
        first = self.message('r0-s0.webp', 'user')
        start = {'messages': [first], 'sid': 'example', 'tools': []}
        with patch('verl_osworld_loop.tasks.openai_chat_start', AsyncMock(return_value=start)) as begin, \
             patch('verl_osworld_loop.tasks.openai_chat_obs', AsyncMock(side_effect=observations)), \
             patch('verl_osworld_loop.tasks.openai_chat_end', AsyncMock()) as cancel:
            try:
                output = await self.loop.run({}, extra_info={'task_index': 'calc'})
            finally:
                self.assertEqual(cancel.await_count, begin.await_count)
        return ids, output

    async def test_two_screens_and_native_multimodal_postprocess(self):
        import torch
        from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
        ids, output = await self.run_fixture([
            {'finish': False, 'messages': [self.message('r1-s0.webp', 'tool')]},
            {'finish': True, 'status': 'completed', 'reward': 0.5}])
        self.assertEqual(output.reward_score, 0.5)
        self.assertEqual(output.num_turns, 2)
        self.assertEqual([x for x, m in zip(output.response_ids, output.response_mask) if m], ids * 2)
        self.assertEqual(output.response_mask[-1], 1)
        self.assertIn(0, output.response_mask)
        self.assertEqual(self.server.generate.await_args.kwargs['prompt_ids'], output.prompt_ids + output.response_ids[:-len(ids)])
        worker = object.__new__(AgentLoopWorker)
        worker.processor = self.processor
        worker.tokenizer = self.processor.tokenizer
        worker.mm_processor_kwargs = {}
        full = torch.tensor([output.prompt_ids + output.response_ids])
        mm = worker._compute_multi_modal_inputs(output, full)
        self.assertEqual(len(mm['image_grid_thw']), 2)
        self.assertEqual(int((full == self.processor.image_token_id).sum()),
                         int(mm['image_grid_thw'].prod(-1).sum()) // self.processor.image_processor.merge_size**2)
        pos = worker._compute_position_ids(full, torch.ones_like(full), mm)
        self.assertEqual(pos.shape, (1, 4, full.shape[1]))

    async def test_unscored_episode_aborts_before_update(self):
        invalid = {'finish': True, 'status': 'task error', 'reward': 0}
        with self.assertRaisesRegex(RuntimeError, 'Unscored OSWorld'):
            await self.run_fixture([invalid, invalid])
        _, output = await self.run_fixture([invalid, {'finish': True, 'status': 'completed', 'reward': 0}])
        self.assertEqual(output.reward_score, 0)
        self.assertEqual(output.extra_fields['reward_extra_info']['osworld_infra_retries'], 1)

    def test_equal_length_visual_positions_remain_on_token_axis(self):
        import torch
        from tensordict import TensorDict
        from verl.workers.utils.padding import left_right_2_no_padding

        positions = torch.arange(48).reshape(2, 4, 6)
        mask = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
        batch = TensorDict({'input_ids': torch.zeros_like(mask), 'attention_mask': mask,
                            'response_mask': mask[:, -2:], 'position_ids': positions}, batch_size=[2])
        packed = left_right_2_no_padding(batch)['position_ids']
        expected = torch.cat([positions[i, :, m.bool()] for i, m in enumerate(mask)], dim=-1)
        torch.testing.assert_close(packed.values(), expected)

    async def test_visual_context_segmentation_splits_long_episode_and_lazy_mm(self):
        import numpy as np
        import torch
        from tensordict import TensorDict
        from verl import DataProto
        from verl.utils import tensordict_utils as tu
        from verl.utils.model import extract_multi_modal_inputs
        from verl_osworld_loop import OSWorldAgentLoop
        from verl_osworld_trainer import (
            OSWorldAgentLoopWorker,
            expand_segments_and_pad,
            freeze_vision_module,
            materialize_micro_batch_images,
        )

        # Configure small image window (keep=2, remove_thresh=2 -> max 4 images/segment) over 6 turns.
        self.loop.images_to_keep = 2
        self.loop.min_removal_threshold = 2
        self.loop.task_kwargs = {'max_rounds': 6}
        observations = [
            {'finish': False, 'messages': [self.message('r1-s0.webp', 'tool')]} for _ in range(5)
        ] + [{'finish': True, 'status': 'completed', 'reward': 1.0}]
        _, output = await self.run_fixture(observations)
        self.assertEqual(output.extra_fields['cua_num_segments'], 2)
        self.assertEqual(output.extra_fields['cua_episode_reward'], 1.0)
        self.assertEqual(output.extra_fields['cua_episode_turns'], 6)
        self.assertEqual(output.reward_score, 0.0)
        self.assertEqual(output.num_turns, 4)
        self.assertEqual(len(output.multi_modal_data['images']), 4)
        extras = output.extra_fields['cua_extra_segments']
        self.assertEqual(len(extras), 1)
        self.assertEqual(extras[0]['num_turns'], 2)
        self.assertEqual(extras[0]['reward_score'], 1.0)
        self.assertEqual(len(extras[0]['image_bytes']), 3)  # 2 kept + 1 new screenshot in seg 1
        # Sticky vLLM session: every turn across both segments must use the exact same request_id.
        req_ids = {call.kwargs['request_id'] for call in self.server.generate.await_args_list}
        self.assertEqual(len(req_ids), 1)
        self.assertIn('osworld_mm_seconds', output.extra_fields['reward_extra_info'])
        self.assertIn('osworld_slot_wait_seconds', output.extra_fields['reward_extra_info'])
        self.assertGreater(output.extra_fields['reward_extra_info']['osworld_decode_tokens'], 0)

        # Verify OSWorldAgentLoopWorker uses fast_image_grid_thw (without calling super) and strips pixel_values.
        worker = object.__new__(OSWorldAgentLoopWorker)
        worker.processor = self.processor
        worker.tokenizer = self.processor.tokenizer
        worker.mm_processor_kwargs = {}
        worker.rollout_config = SimpleNamespace(prompt_length=4096, response_length=12288)
        worker.reward_loop_worker_handles = None
        worker.distillation_enabled = False
        train_output = output.model_copy(update={'extra_fields': dict(output.extra_fields)})
        with patch('verl_osworld_trainer.AgentLoopWorker._compute_multi_modal_inputs',
                   side_effect=AssertionError('should use analytic fast_image_grid_thw')):
            internal = await worker._agent_loop_postprocess(train_output, validate=False, raw_prompt=[])
        mm = internal.multi_modal_inputs
        self.assertNotIn('pixel_values', mm)
        self.assertIn('_cua_image_bytes', mm)
        self.assertIn('image_grid_thw', mm)
        self.assertIn('images_seqlens', mm)
        for segment_mm, expected in ((mm, output.extra_fields['cua_image_bytes']),
                                     (internal.extra_fields['cua_extra_segments'][0]['multi_modal_inputs'],
                                      extras[0]['image_bytes'])):
            self.assertEqual(segment_mm['_cua_image_bytes'].dtype, torch.uint8)
            self.assertEqual(segment_mm['_cua_image_lengths'].tolist(), [len(blob) for blob in expected])
            self.assertEqual(segment_mm['_cua_image_bytes'].numpy().tobytes(), b''.join(expected))

        # Each dynamically dispatched episode is a separate DataProto before the trainer joins them.
        from episode_grpo import compute_episode_grpo_advantage
        from omegaconf import OmegaConf
        from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

        actor = OmegaConf.create(dict(clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.28, global_batch_info={}))
        _, short = await self.run_fixture([{'finish': True, 'status': 'completed', 'reward': 0.0}])
        short_internal = await worker._agent_loop_postprocess(short, validate=False, raw_prompt=[])
        for first, second in ((short_internal, internal), (internal, short_internal)):
            joined = DataProto.concat([worker._postprocess([row]) for row in (first, second)])
            joined.non_tensor_batch['uid'] = np.array(['same-prompt'] * 2, dtype=object)
            batch, metrics = expand_segments_and_pad(joined, pad_multiple=8, pad_token_id=worker.tokenizer.pad_token_id)
            self.assertEqual(metrics['cua/padding_rows'], 5)
            self.assertEqual(batch.batch['rm_scores'].sum().item(), 1.0)
            batch.reorder(torch.arange(7, -1, -1))
            batch.batch['token_level_rewards'] = batch.batch['rm_scores']
            compute_episode_grpo_advantage(batch, 'episode_grpo')
            for row, uid in enumerate(batch.non_tensor_batch['cua_episode_uid']):
                advantage = batch.batch['advantages'][row]
                mask = batch.batch['response_mask'][row].bool()
                self.assertFalse(advantage[~mask].any())
                if batch.non_tensor_batch['cua_is_padding'][row]:
                    self.assertFalse(mask.any())
                elif uid == internal.extra_fields['cua_episode_uid']:
                    self.assertTrue((advantage[mask] > 0).all())
                else:
                    self.assertEqual(uid, short_internal.extra_fields['cua_episode_uid'])
                    self.assertTrue((advantage[mask] < 0).all())
            action_mask = batch.batch['response_mask'].bool()
            old = batch.batch['rollout_log_probs']
            expected = -(1 + batch.batch['responses'][action_mask] % 13).to(old.dtype)
            torch.testing.assert_close(old[action_mask], expected)
            self.assertFalse(old[~action_mask].any())
            current = old.detach().clone().requires_grad_()
            loss, _ = compute_policy_loss_vanilla(old, current, batch.batch['advantages'], action_mask, config=actor)
            loss.backward()
            self.assertTrue(torch.isfinite(current.grad).all())
            self.assertFalse(current.grad[~action_mask].any())
            self.assertTrue((current.grad[action_mask] != 0).all())

        # Exercise native grid processing and PNG encoding when original bytes are unavailable.
        output.extra_fields.pop('cua_image_bytes')
        with patch('verl_osworld_trainer.fast_image_grid_thw', return_value=None):
            fallback = await worker._agent_loop_postprocess(output, validate=True, raw_prompt=[])
        self.assertEqual(fallback.reward_score, 1.0)
        self.assertNotIn('cua_extra_segments', fallback.extra_fields)
        self.assertIsNone(fallback.multi_modal_data)
        self.assertNotIn('cua_image_bytes', fallback.extra_fields)

        # Verify lazy materialization on a TensorDict containing both real and empty padding rows.
        td = TensorDict({'input_ids': torch.zeros(2, 4, dtype=torch.long)}, batch_size=[2])
        tu.assign_non_tensor_stack(td, 'multi_modal_inputs', [fallback.multi_modal_inputs, {}])
        mat = materialize_micro_batch_images(td, self.processor)
        extracted = extract_multi_modal_inputs(mat.get('multi_modal_inputs', []))
        self.assertIn('pixel_values', extracted)
        self.assertNotIn('_cua_image_bytes', extracted)
        self.assertNotIn('_cua_image_lengths', extracted)
        self.assertEqual(len(extracted['image_grid_thw']), 4)
        expected_pixels = self.processor.image_processor(images=output.multi_modal_data['images'],
                                                        return_tensors='pt')['pixel_values']
        torch.testing.assert_close(extracted['pixel_values'], expected_pixels)

        # Verify freeze_vision_module freezes visual params and prunes them from optimizer.
        class DummyVLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = torch.nn.Linear(4, 4)
                self.lm = torch.nn.Linear(4, 4)

        model = DummyVLM()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        frozen = freeze_vision_module(model, opt)
        self.assertEqual(frozen, 2)
        self.assertTrue(all(not p.requires_grad for p in model.visual.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.lm.parameters()))
        self.assertEqual(len(opt.param_groups[0]['params']), 2)

        # Verify expand_segments_and_pad unpacks extra segments and pads to multiple of pad_multiple.
        seg1_prompt = torch.zeros(1, 4, dtype=torch.long)
        seg1_resp = torch.ones(1, 4, dtype=torch.long)
        seg1_attn = torch.ones(1, 8, dtype=torch.long)
        seg1_mask = torch.tensor([[1, 1, 0, 0]], dtype=torch.long)
        seg1_pos = torch.arange(8).view(1, 1, 8).expand(1, 4, 8).clone()
        extra_packed = [{
            'prompts': seg1_prompt,
            'responses': seg1_resp,
            'input_ids': torch.cat([seg1_prompt, seg1_resp], dim=1),
            'position_ids': seg1_pos,
            'response_mask': seg1_mask,
            'attention_mask': seg1_attn,
            'rollout_log_probs': torch.zeros(1, 4),
            'reward_score': 1.0,
            'multi_modal_inputs': {'_cua_image_bytes': extras[0]['image_bytes'][:1]},
            'num_turns': 2,
            'episode_uid': 'ep0',
            'segment_idx': 1,
            'num_segments': 2,
            'is_last_segment': True,
            'episode_reward': 1.0,
            'episode_turns': 6,
        }]
        base_batch = DataProto.from_dict(
            tensors={
                'prompts': torch.zeros(2, 4, dtype=torch.long),
                'responses': torch.ones(2, 4, dtype=torch.long),
                'input_ids': torch.ones(2, 8, dtype=torch.long),
                'position_ids': torch.arange(8).view(1, 1, 8).expand(2, 4, 8).clone(),
                'response_mask': torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.long),
                'attention_mask': torch.ones(2, 8, dtype=torch.long),
                'rollout_log_probs': torch.zeros(2, 4),
                'rm_scores': torch.tensor([[0., 0., 0., 0.], [0., 0., 0., 0.]]),
            },
            non_tensors={
                'uid': np.array(['g0', 'g0'], dtype=object),
                'multi_modal_inputs': np.array([{}, {}], dtype=object),
                '__num_turns__': np.array([4, 1], dtype=np.int32),
                'cua_episode_uid': np.array(['ep0', 'ep1'], dtype=object),
                'cua_segment_idx': np.array([0, 0], dtype=np.int32),
                'cua_num_segments': np.array([2, 1], dtype=np.int32),
                'cua_is_last_segment': np.array([False, True], dtype=bool),
                'cua_episode_reward': np.array([1.0, 0.0], dtype=np.float32),
                'cua_episode_turns': np.array([6, 1], dtype=np.int32),
                'cua_extra_segments': np.array([extra_packed, None], dtype=object),
            },
        )
        expanded, ep_metrics = expand_segments_and_pad(base_batch, pad_multiple=4, pad_token_id=0)
        self.assertEqual(len(expanded), 4)
        self.assertEqual(ep_metrics['cua/episode_reward/mean'], 0.5)
        self.assertEqual(ep_metrics['cua/padding_rows'], 1)
        self.assertEqual(expanded.non_tensor_batch['cua_is_padding'].tolist(), [False, False, False, True])
        self.assertEqual(expanded.batch['rm_scores'][1].sum().item(), 1.0)
        self.assertEqual(expanded.batch['response_mask'][3].sum().item(), 0)
        self.assertEqual(expanded.batch['attention_mask'][3].sum().item(), 2)

    async def test_start_session_with_retry_handles_transient_400(self):
        import aiohttp
        from verl_osworld_loop import start_session_with_retry

        err_400 = aiohttp.ClientResponseError(SimpleNamespace(real_url='http://x'), (), status=400, message='busy')
        err_500 = aiohttp.ClientResponseError(SimpleNamespace(real_url='http://x'), (), status=500, message='boom')
        with patch('verl_osworld_loop.tasks.openai_chat_start',
                   AsyncMock(side_effect=[err_400, err_400, {'sid': 'ok'}])) as mock_start, \
             patch('verl_osworld_loop.asyncio.sleep', AsyncMock()):
            res = await start_session_with_retry('t0', 'osworld-pilot', 'http://x', {}, max_attempts=5, wait_seconds=0.0)
            self.assertEqual(res['sid'], 'ok')
            self.assertEqual(mock_start.await_count, 3)
        with patch('verl_osworld_loop.tasks.openai_chat_start', AsyncMock(side_effect=err_500)), \
             patch('verl_osworld_loop.asyncio.sleep', AsyncMock()):
            with self.assertRaises(aiohttp.ClientResponseError):
                await start_session_with_retry('t0', 'osworld-pilot', 'http://x', {}, max_attempts=5, wait_seconds=0.0)


if __name__ == '__main__':
    unittest.main()
