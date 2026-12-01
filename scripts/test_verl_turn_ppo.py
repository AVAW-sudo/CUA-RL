"""Check turn boundaries, state values, full-reply clipping and per-episode weighting."""
import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec('verl'), 'requires the AIS verl overlay')
class TurnPPOTests(unittest.TestCase):
    def test_gae_uses_pre_action_values_and_discounts_once_per_turn(self):
        import torch
        from verl_turn_ppo import compute_turn_advantage
        batch = {
            'response_mask': torch.tensor([[1, 1, 0, 0, 1], [1, 0, 0, 0, 0]]),
            'token_level_rewards': torch.tensor([[0., 0., 0., 0., 1.], [0., 0., 0., 0., 0.]]),
            'values': torch.tensor([[.2, 90., 80., 70., .4], [.1, 99., 99., 99., 99.]]),
        }
        data = SimpleNamespace(batch=batch, non_tensor_batch={'__num_turns__': [2, 1]})
        compute_turn_advantage(data, 'turn_gae', gamma=.5, lam=.75)
        torch.testing.assert_close(batch['returns'], torch.tensor([[.5, .5, 0., 0., 1.], [0., 0., 0., 0., 0.]]))
        raw = torch.tensor([.225, .6, -.1])
        a, b, c = ((raw - raw.mean()) / raw.var(unbiased=False).sqrt()).tolist()
        torch.testing.assert_close(batch['advantages'], torch.tensor([[a, a, 0., 0., b], [c, 0., 0., 0., 0.]]))
        data.non_tensor_batch['__num_turns__'] = [3, 1]
        with self.assertRaisesRegex(ValueError, 'boundaries'):
            compute_turn_advantage(data, 'turn_gae', gamma=1., lam=1.)

    def test_reply_ratio_and_observation_gradients(self):
        import torch
        from verl_turn_ppo import turn_policy_loss
        mask = torch.tensor([[1, 1, 0, 1], [1, 0, 0, 0]])
        ratios = torch.tensor([[1.5, 2/3, 5., 2.], [1., 6., 4., 5.]])
        logs = ratios.log().requires_grad_()
        advantages = torch.tensor([[1., 1., 0., 1.], [-1., 0., 0., 0.]])
        cfg = SimpleNamespace(clip_ratio_low=.2, clip_ratio_high=.2, global_batch_info={'global_batch_size':2})
        loss, metrics = turn_policy_loss(torch.zeros_like(logs), logs, advantages, mask, 'token-mean', cfg)
        self.assertAlmostEqual(loss.item(), -0.05, places=5)
        self.assertAlmostEqual(metrics['turn_clipfrac'], 1/3, places=5)
        loss.backward()
        torch.testing.assert_close(logs.grad, torch.tensor([[-.25, -.25, 0., 0.], [.5, 0., 0., 0.]]))

    def test_critic_gradients_only_on_pre_action_states(self):
        import torch
        from tensordict import TensorDict
        from verl.utils import tensordict_utils as tu
        from verl_turn_ppo import turn_value_loss
        # no_padding_2_padding maps model position 1 -> response token 0 for this two-token prompt.
        states = torch.tensor([0., .2, .8, .9, .4, 0.], requires_grad=True)
        nested = torch.nested.nested_tensor_from_jagged(states, offsets=torch.tensor([0, 6]))
        data = TensorDict({'prompts':torch.ones(1,2), 'responses':torch.ones(1,4),
                           'attention_mask':torch.ones(1,6,dtype=torch.long), 'response_mask':torch.tensor([[1,1,0,1]]),
                           'returns':torch.ones(1,4)}, batch_size=[1])
        tu.assign_non_tensor(data, dp_size=1, global_batch_size=1)
        loss, metrics = turn_value_loss({'values': nested}, data)
        self.assertAlmostEqual(loss.item(), .25, places=5)
        self.assertIn('critic/turn_explained_var', metrics)
        loss.backward()
        torch.testing.assert_close(states.grad, torch.tensor([0., -.4, 0., 0., -.3, 0.]))

    def test_multisegment_gae_bootstraps_across_segments_and_excludes_padding(self):
        import numpy as np
        import torch
        from tensordict import TensorDict
        from verl.utils import tensordict_utils as tu
        from verl_turn_ppo import compute_turn_advantage, turn_policy_loss, turn_value_loss

        # Episode A has 2 segments (2 turns + 1 turn = 3 turns total); Episode B has 1 segment (1 turn); row 3 is DP padding.
        batch = {
            'response_mask': torch.tensor([
                [1, 0, 1, 0],  # ep A, seg 0 (2 turns)
                [1, 1, 0, 0],  # ep A, seg 1 (1 turn, terminal reward = 1.0)
                [1, 0, 0, 0],  # ep B, seg 0 (1 turn, terminal reward = 0.0)
                [0, 0, 0, 0],  # DP padding (0 turns)
            ]),
            'token_level_rewards': torch.tensor([
                [0., 0., 0., 0.],
                [0., 1., 0., 0.],
                [0., 0., 0., 0.],
                [0., 0., 0., 0.],
            ]),
            'values': torch.tensor([
                [.1, 99., .2, 99.],
                [.5, 99., 99., 99.],
                [.3, 99., 99., 99.],
                [77., 77., 77., 77.],
            ]),
        }
        non_tensor = {
            '__num_turns__': np.array([2, 1, 1, 0], dtype=np.int32),
            'cua_episode_uid': np.array(['epA', 'epA', 'epB', '__pad_0'], dtype=object),
            'cua_segment_idx': np.array([0, 1, 0, 0], dtype=np.int32),
            'cua_is_padding': np.array([False, False, False, True], dtype=bool),
        }
        data = SimpleNamespace(batch=batch, non_tensor_batch=non_tensor, meta_info={})
        gamma, lam = 0.5, 0.8
        compute_turn_advantage(data, 'turn_gae', gamma=gamma, lam=lam)

        # Continuous returns for ep A across segments: t2=1.0, t1=0.5, t0=0.25; ep B: t0=0.0; pad=0.0
        torch.testing.assert_close(batch['returns'], torch.tensor([
            [.25, 0., .5, 0.],
            [1., 1., 0., 0.],
            [0., 0., 0., 0.],
            [0., 0., 0., 0.],
        ]))
        # Continuous GAE across segment boundary:
        # t2 (seg1,t0): delta2 = 1.0 - 0.5 = 0.5 -> adv2 = 0.5
        # t1 (seg0,t1): delta1 = 0 + 0.5*0.5 - 0.2 = 0.05 -> adv1 = 0.05 + 0.4*0.5 = 0.25
        # t0 (seg0,t0): delta0 = 0 + 0.5*0.2 - 0.1 = 0.0  -> adv0 = 0.0 + 0.4*0.25 = 0.10
        # epB t0: deltaB = 0 - 0.3 = -0.3 -> advB = -0.3
        raw = torch.tensor([0.10, 0.25, 0.50, -0.30])
        w = (raw - raw.mean()) * torch.rsqrt(raw.var(unbiased=False) + 1e-8)
        # Episode-equal row scales (n_rows=4, num_episodes=2):
        # epA seg0 (2/3 turns): (2/3)*(4/2) = 4/3; epA seg1 (1/3 turns): (1/3)*(4/2) = 2/3; epB: 2.0; pad: 0.0
        torch.testing.assert_close(batch['advantages'], torch.tensor([
            [w[0] * 4/3, 0., w[1] * 4/3, 0.],
            [w[2] * 2/3, w[2] * 2/3, 0., 0.],
            [w[3] * 2.0, 0., 0., 0.],
            [0., 0., 0., 0.],
        ]))
        torch.testing.assert_close(batch['turn_weights'], torch.tensor([
            [4/3, 0., 4/3, 0.],
            [2/3, 2/3, 0., 0.],
            [2.0, 0., 0., 0.],
            [0., 0., 0., 0.],
        ]))
        self.assertIn('cua_turn_explained_var', data.meta_info)

        # Verify exact episode-equal policy loss equivalence vs unsegmented, unpadded 2-episode batch.
        log_p = torch.zeros(4, 4, requires_grad=True)
        cfg = SimpleNamespace(clip_ratio_low=0.2, clip_ratio_high=0.2, global_batch_info={'global_batch_size': 4})
        loss, _ = turn_policy_loss(torch.zeros(4, 4), log_p, batch['advantages'], batch['response_mask'], 'token-mean', cfg)
        expected_ep_loss = -0.5 * ((w[0] + w[1] + w[2]) / 3.0 + w[3])
        self.assertAlmostEqual(loss.item(), expected_ep_loss.item(), places=5)
        loss.backward()
        self.assertEqual(log_p.grad[3].abs().sum().item(), 0.0)

        # Verify all-padding micro-batch produces finite zero loss and zero gradients.
        zero_mask = torch.zeros(2, 4, dtype=torch.long)
        zero_log = torch.zeros(2, 4, requires_grad=True)
        z_loss, z_metrics = turn_policy_loss(torch.zeros(2, 4), zero_log, torch.zeros(2, 4), zero_mask, 'token-mean', cfg)
        self.assertEqual(z_loss.item(), 0.0)
        z_loss.backward()
        self.assertEqual(zero_log.grad.abs().sum().item(), 0.0)
        self.assertEqual(z_metrics['turns_per_episode'], 0.0)

        # Verify turn_value_loss respects turn_weights and ignores padding rows.
        pred_vals = torch.zeros(4, 6, requires_grad=True)
        offsets = torch.tensor([0, 6, 12, 18, 24])
        nested = torch.nested.nested_tensor_from_jagged(pred_vals.reshape(-1), offsets=offsets)
        td = TensorDict({
            'prompts': torch.ones(4, 2),
            'responses': torch.ones(4, 4),
            'attention_mask': torch.ones(4, 6, dtype=torch.long),
            'response_mask': batch['response_mask'],
            'returns': batch['returns'],
            'turn_weights': batch['turn_weights'],
        }, batch_size=[4])
        tu.assign_non_tensor(td, dp_size=1, global_batch_size=4)
        v_loss, v_metrics = turn_value_loss({'values': nested}, td)
        # Expected episode-equal critic MSE: 0.5 * [ mean(0.25^2, 0.5^2, 1.0^2)/2 + mean(0.0^2)/2 ]
        expected_v = 0.5 * 0.5 * ((0.25**2 + 0.5**2 + 1.0**2) / 3.0 + 0.0)
        self.assertAlmostEqual(v_loss.item(), expected_v, places=5)
        self.assertIn('critic/turn_explained_var', v_metrics)
        v_loss.backward()
        self.assertEqual(pred_vals.grad[3].abs().sum().item(), 0.0)
