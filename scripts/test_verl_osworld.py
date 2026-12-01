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


if __name__ == '__main__':
    unittest.main()
