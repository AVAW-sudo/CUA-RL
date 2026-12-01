import json
import tempfile
import unittest

import torch

from ais_reviewed_grpo import ROOT, training_config
from cua_ppo import TokenCritic, complete_prompt_batch, episode_gae, prefix_features, valid_trajectories
from trainer_save_boundary import add_final_save


def config():
    return training_config(ROOT, json.loads((ROOT / 'configs/original-rl-pilot-pipeline.json').read_text()), 'ppo')


def piece(reward, mask):
    return {'reward': reward, 'multi_modal_inputs': {'pixel_values': 'object ref'},
            'loss_tokens': sum(mask), 'loss_mask': torch.tensor([mask])}


class TokenPpoTests(unittest.TestCase):
    def test_tp_features_and_next_token_alignment(self):
        logits = torch.arange(7 * 24).view(1, 7, 24)
        mask = torch.tensor([[0, 1, 0, 1, 1, 0, 0]])
        want = logits[0, [0, 2, 3]][:, [0, 4, 9, 14, 19]]
        full = prefix_features(logits, mask, 5)
        shards = logits.chunk(2, dim=-1)
        recovered = sum(prefix_features(x, mask, 5, i, 2) for i, x in enumerate(shards))
        self.assertTrue(torch.equal(want, full) and torch.equal(want, recovered))

    def test_gae_bootstrap_and_terminal_reward(self):
        old = torch.tensor([0.2, 0.4, 0.6])
        values = episode_gae(old, 1., 0.9, 0.5)
        self.assertTrue(torch.allclose(values, torch.tensor([0.304, 0.32, 0.4])))
        self.assertTrue(torch.allclose(episode_gae(old, 1., 1., 1.) + old, torch.ones(3)))

    def test_multisegment_targets_mask_whitening_resume_and_padding(self):
        cfg = config()
        cfg['advantage']['lam'] = 0.5
        critic = TokenCritic(cfg)
        a, b, c = piece(1., [0, 1, 0, 1]), piece(1., [0, 0, 1]), piece(0., [0, 1])
        features = [torch.randn(s['loss_tokens'], 64) for s in (a, b, c)]
        # A missing episode keeps its attempt slot. Stray worker outputs must not shift credit.
        episodes = valid_trajectories([[a, b], None, [c]], 3)
        with self.assertRaisesRegex(ValueError, 'segment count'):
            critic.update(episodes, [*features, features[-1]], lambda x: x)
        metrics = critic.update(episodes, features, lambda x: x)
        adv = torch.tensor([0.25, 0.5, 1., 0.])
        expected = (adv - adv.mean()) / adv.std(unbiased=False)
        result = torch.cat([s['advantages'][s['loss_mask'].bool()] for s in (a, b, c)])
        self.assertTrue(torch.allclose(result, expected))
        self.assertTrue(all((s['advantages'][~s['loss_mask'].bool()] == 0).all() for s in (a, b, c)))
        self.assertEqual(metrics['action_tokens'], 4)
        self.assertGreater(metrics['grad_norm'], 0.)
        with tempfile.TemporaryDirectory() as directory:
            sampler = torch.Generator().manual_seed(117)
            critic.save(directory, sampler)
            restored = TokenCritic(cfg)
            sampler2 = torch.Generator()
            restored.load(directory, sampler2)
            self.assertTrue(torch.equal(sampler.get_state(), sampler2.get_state()))
            self.assertEqual(critic.update(episodes, features, lambda x: x),
                             restored.update(episodes, features, lambda x: x))
            for x, y in zip(critic.head.parameters(), restored.head.parameters()):
                self.assertTrue(torch.equal(x, y))

    def test_partial_group_and_small_custom_manifest(self):
        good = piece(-0.2, [0, 1])
        incomplete = {**good, 'multi_modal_inputs': {}}
        self.assertEqual(valid_trajectories([[good], [good, incomplete], None, []], 4), [[good]])
        with self.assertRaisesRegex(RuntimeError, 'completed attempts'):
            valid_trajectories([[good]], 2)
        self.assertEqual(sorted(complete_prompt_batch([1], 3, 3, torch.Generator())), [0, 1, 2])

    def test_small_dp_batches_only_count_real_segments(self):
        from agentrl.trainer.utils.utils import pack
        item = {'seq_len': 8, 'image_num': 1, 'loss_weight': 2}
        bins = pack([item], max_tokens=16, multiple_of=3, zero_weight_padding=True)
        self.assertEqual(len(bins), 3)
        self.assertEqual(sum(p['loss_weight'] for b in bins for p in b), 2)
        self.assertEqual(sum(not p.get('dp_padding') for b in bins for p in b), 1)
        self.assertNotIn('dp_padding', item)

    def test_saved_trainer_publishes_actor_critic_then_marker(self):
        file = ROOT / 'SCALE-CUA/scalecua_rl/examples/training/async_trainer.py'
        s = add_final_save(file.read_text())
        compile(s, str(file), 'exec')
        for block in s.split('ray.get(actor.save_checkpoint(str(checkpoint_dir)))')[1:]:
            self.assertLess(block.index('critic.save(checkpoint_dir'), block.index('marker_tmp.replace'))
        self.assertEqual(s.count('critic.save(checkpoint_dir'), 2)


if __name__ == '__main__':
    unittest.main()
