"""Turn-level PPO for OSWorld's alternating sampled replies and masked observations."""
import torch
from torch.nn import functional as F

from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss
from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding


class TurnLayout:
    def __init__(self, response_mask):
        self.tokens = response_mask.bool()
        self.starts = self.tokens & ~F.pad(self.tokens[:, :-1], (1, 0), value=False)
        self.count = self.starts.sum(1)
        if (self.count == 0).any():
            raise ValueError('OSWorld trajectory has no sampled GUI reply')
        self.index = (self.starts.long().cumsum(1) - 1).clamp_min(0)
        self.valid = torch.arange(self.count.max(), device=response_mask.device)[None, :] < self.count[:, None]

    def sum(self, values, mask):
        result = values.new_zeros(self.valid.shape)
        return result.scatter_add(1, self.index, values.masked_fill(~mask, 0))

    def expand(self, turns):
        return turns.gather(1, self.index).masked_fill(~self.tokens, 0)


@torch.no_grad()
def compute_turn_advantage(data, adv_estimator, gamma, lam, **kwargs):
    if adv_estimator != 'turn_gae':
        raise ValueError(f'Unexpected estimator for the Turn-PPO driver: {adv_estimator}')
    batch = data.batch
    layout = TurnLayout(batch['response_mask'])
    reported = torch.as_tensor(data.non_tensor_batch['__num_turns__'], device=layout.count.device)
    if not torch.equal(layout.count, reported):
        raise ValueError('OSWorld sampled reply boundaries disagree with rollout turn counts')
    rewards = batch['token_level_rewards']
    if rewards.masked_select(~layout.tokens).ne(0).any():
        raise ValueError('Reward on an observation or padding token')

    # verl aligns values[:, t] to the hidden state immediately before response token t.
    value = layout.sum(batch['values'].float(), layout.starts)
    reward = layout.sum(rewards.float(), layout.tokens)
    advantage = torch.zeros_like(value)
    returns = torch.zeros_like(value)
    next_value = next_advantage = next_return = torch.zeros_like(value[:, 0])
    for t in reversed(range(value.shape[1])):
        delta = reward[:, t] + gamma * next_value - value[:, t]
        next_advantage = (delta + gamma * lam * next_advantage).masked_fill(~layout.valid[:, t], 0)
        next_return = (reward[:, t] + gamma * next_return).masked_fill(~layout.valid[:, t], 0)
        advantage[:, t], returns[:, t] = next_advantage, next_return
        next_value = value[:, t]

    # Whiten once per decision across the rollout batch, before minibatching.
    samples = advantage[layout.valid]
    advantage = (advantage - samples.mean()) * torch.rsqrt(samples.var(unbiased=False) + 1e-8)
    batch['advantages'] = layout.expand(advantage)
    batch['returns'] = layout.expand(returns)
    batch['values'] = layout.expand(value)
    return data


@register_policy_loss('turn_ppo')
def turn_policy_loss(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config,
                     rollout_is_weights=None):
    if rollout_is_weights is not None:
        raise ValueError('Turn-PPO expects on-policy rollouts without token importance weights')
    layout = TurnLayout(response_mask)
    log_ratio = layout.sum(log_prob.float() - old_log_prob.float(), layout.tokens)
    # The probability of a whole reply is the product of its conditional probabilities.
    # Bound the exponent for floating-point safety before the PPO clip.
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - config.clip_ratio_low, 1 + config.clip_ratio_high)
    adv = layout.sum(advantages, layout.starts)
    surrogate = torch.minimum(ratio * adv, clipped * adv)
    loss = agg_loss(-surrogate, layout.valid, 'seq-mean-token-mean', **config.global_batch_info)
    return loss, {'turn_clipfrac': (ratio[layout.valid] != clipped[layout.valid]).float().mean().detach().item(),
                  'turns_per_episode': layout.count.float().mean().item()}


def turn_value_loss(model_output, data, dp_group=None):
    predictions = no_padding_2_padding(model_output['values'], data).float()
    fields = data.select('returns', 'response_mask').to_padded_tensor()
    layout = TurnLayout(fields['response_mask'])
    # One state-value target per turn, equally weighted within each trajectory.
    squared = 0.5 * (predictions - fields['returns']).square()
    loss = agg_loss(squared, layout.starts, 'seq-mean-token-mean',
                    dp_size=data['dp_size'], global_batch_size=data['global_batch_size'])
    return loss, {'critic/turn_value_loss': Metric(value=loss.detach(), aggregation=AggregationType.SUM)}
