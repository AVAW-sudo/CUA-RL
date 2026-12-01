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
        loss, _ = turn_value_loss({'values': nested}, data)
        self.assertAlmostEqual(loss.item(), .25, places=5)
        loss.backward()
        torch.testing.assert_close(states.grad, torch.tensor([0., -.4, 0., 0., -.3, 0.]))
