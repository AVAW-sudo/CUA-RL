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
        import yaml

        model = ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'
        with TemporaryDirectory() as tmp:
            turn_cfg = compose_config([str(i) for i in range(16)], Path(tmp), model, 'http://localhost', 8, 1, 24, False,
                                      algorithm='turn-ppo')
            self.assertEqual(turn_cfg.algorithm.adv_estimator, 'turn_gae')
            self.assertAlmostEqual(turn_cfg.algorithm.lam, 0.95)
            self.assertTrue(turn_cfg.critic.enable)
            agent = yaml.safe_load((Path(tmp) / 'agent.yaml').read_text())[0]
            self.assertEqual(agent['images_to_keep'], 5)
            self.assertEqual(agent['min_removal_threshold'], 5)
            self.assertEqual(agent['concurrency'], 3)
        with TemporaryDirectory() as tmp:
            grpo_cfg = compose_config([str(i) for i in range(16)], Path(tmp), model, 'http://localhost', 8, 1, 16, False,
                                      algorithm='grpo')
            self.assertFalse(grpo_cfg.critic.enable)
            self.assertEqual(grpo_cfg.algorithm.adv_estimator, 'episode_grpo')
            self.assertAlmostEqual(grpo_cfg.actor_rollout_ref.actor.clip_ratio_high, 0.28)
            self.assertEqual(grpo_cfg.actor_rollout_ref.actor.ppo_epochs, 1)
            self.assertTrue(grpo_cfg.actor_rollout_ref.actor.freeze_vision_tower)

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
        self.server.generate.return_value = SimpleNamespace(token_ids=ids, log_probs=[-1.] * len(ids), stop_reason='completed')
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

        # Verify OSWorldAgentLoopWorker strips pixel_values and ships compact _cua_image_bytes.
        worker = object.__new__(OSWorldAgentLoopWorker)
        worker.processor = self.processor
        worker.tokenizer = self.processor.tokenizer
        worker.mm_processor_kwargs = {}
        full = torch.tensor([output.prompt_ids + output.response_ids])
        mm = worker._compute_multi_modal_inputs(output, full)
        self.assertNotIn('pixel_values', mm)
        self.assertIn('_cua_image_bytes', mm)
        self.assertIn('image_grid_thw', mm)
        self.assertEqual(len(mm['_cua_image_bytes']), 4)

        # Verify lazy materialization on a TensorDict containing both real and empty padding rows.
        td = TensorDict({'input_ids': torch.zeros(2, 4, dtype=torch.long)}, batch_size=[2])
        tu.assign_non_tensor_stack(td, 'multi_modal_inputs', [mm, {}])
        mat = materialize_micro_batch_images(td, self.processor)
        extracted = extract_multi_modal_inputs(mat.get('multi_modal_inputs', []))
        self.assertIn('pixel_values', extracted)
        self.assertNotIn('_cua_image_bytes', extracted)
        self.assertEqual(len(extracted['image_grid_thw']), 4)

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

        # Verify validation postprocess restores episode reward and skips extra segments.
        val_worker = object.__new__(OSWorldAgentLoopWorker)
        val_seen = {}
        async def fake_super_post(self_w, out, validate, **kwargs):
            val_seen['reward'] = out.reward_score
            val_seen['has_extra'] = 'cua_extra_segments' in out.extra_fields
            return SimpleNamespace(multi_modal_data={'images': []}, extra_fields=dict(out.extra_fields))

        with patch('verl_osworld_trainer.AgentLoopWorker._agent_loop_postprocess', fake_super_post):
            val_out = await val_worker._agent_loop_postprocess(output, validate=True)
        self.assertEqual(val_seen['reward'], 1.0)
        self.assertFalse(val_seen['has_extra'])
        self.assertIsNone(val_out.multi_modal_data)
        self.assertNotIn('cua_image_bytes', val_out.extra_fields)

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
