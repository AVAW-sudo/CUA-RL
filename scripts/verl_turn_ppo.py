"""Turn-level PPO for OSWorld's alternating sampled replies and masked observations.

Supports continuous cross-segment GAE bootstrapping across Visual Context Segmentation
boundaries, DP padding rows with zero response_mask, episode-equal weighting, and
per-turn critic explained variance diagnostics.
"""
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from verl.trainer.ppo.core_algos import agg_loss, register_policy_loss
from verl.utils.metric import AggregationType, Metric
from verl.workers.utils.padding import no_padding_2_padding


class TurnLayout:
    def __init__(self, response_mask, allow_empty=False):
        self.tokens = response_mask.bool()
        self.starts = self.tokens & ~F.pad(self.tokens[:, :-1], (1, 0), value=False)
        self.count = self.starts.sum(1)
        if not allow_empty and (self.count == 0).any():
            raise ValueError('OSWorld trajectory has no sampled GUI reply')
        self.index = (self.starts.long().cumsum(1) - 1).clamp_min(0)
        max_turns = max(1, int(self.count.max().item())) if response_mask.shape[0] > 0 else 1
        self.valid = torch.arange(max_turns, device=response_mask.device)[None, :] < self.count[:, None]

    def sum(self, values, mask):
        result = values.new_zeros(self.valid.shape)
        return result.scatter_add(1, self.index, values.masked_fill(~mask, 0))

    def expand(self, turns):
        return turns.gather(1, self.index).masked_fill(~self.tokens, 0)


def _explained_variance(predictions, targets):
    if targets.numel() < 2:
        return 0.0
    var_y = torch.var(targets, unbiased=False)
    var_diff = torch.var(targets - predictions, unbiased=False)
    return (1.0 - var_diff / (var_y + 1e-5)).detach().item()


@torch.no_grad()
def compute_turn_advantage(data, adv_estimator, gamma, lam, **kwargs):
    if adv_estimator != 'turn_gae':
        raise ValueError(f'Unexpected estimator for the Turn-PPO driver: {adv_estimator}')
    batch = data.batch
    non_tensor = data.non_tensor_batch
    n_rows = batch['response_mask'].shape[0]
    device = batch['response_mask'].device

    raw_pad = non_tensor.get('cua_is_padding')
    is_padding = np.zeros(n_rows, dtype=bool) if raw_pad is None else np.asarray(raw_pad, dtype=bool)
    has_padding = bool(is_padding.any())

    layout = TurnLayout(batch['response_mask'], allow_empty=has_padding)
    pad_tensor = torch.as_tensor(is_padding, device=device, dtype=torch.bool)
    reported = torch.as_tensor(non_tensor['__num_turns__'], device=device)
    if (layout.count[~pad_tensor] == 0).any():
        raise ValueError('OSWorld trajectory has no sampled GUI reply')
    if has_padding and (layout.count[pad_tensor] != 0).any():
        raise ValueError('Padding row must have zero sampled GUI turns')
    if not torch.equal(layout.count[~pad_tensor], reported[~pad_tensor]):
        raise ValueError('OSWorld sampled reply boundaries disagree with rollout turn counts')

    rewards = batch['token_level_rewards']
    if rewards.masked_select(~layout.tokens).ne(0).any():
        raise ValueError('Reward on an observation or padding token')

    # verl aligns values[:, t] to the hidden state immediately before response token t.
    value = layout.sum(batch['values'].float(), layout.starts)
    reward = layout.sum(rewards.float(), layout.tokens)
    advantage = torch.zeros_like(value)
    returns = torch.zeros_like(value)

    ep_uids = non_tensor.get('cua_episode_uid')
    seg_indices = non_tensor.get('cua_segment_idx')
    has_multi_segment = False

    if ep_uids is None:
        # Fast single-segment vectorized path.
        next_value = next_advantage = next_return = torch.zeros_like(value[:, 0])
        for t in reversed(range(value.shape[1])):
            delta = reward[:, t] + gamma * next_value - value[:, t]
            next_advantage = (delta + gamma * lam * next_advantage).masked_fill(~layout.valid[:, t], 0)
            next_return = (reward[:, t] + gamma * next_return).masked_fill(~layout.valid[:, t], 0)
            advantage[:, t], returns[:, t] = next_advantage, next_return
            next_value = value[:, t]
        episodes = [[i] for i in range(n_rows) if not is_padding[i]]
    else:
        grouped = defaultdict(list)
        for row_idx in range(n_rows):
            if is_padding[row_idx]:
                continue
            seg_idx = int(seg_indices[row_idx]) if seg_indices is not None else 0
            grouped[ep_uids[row_idx]].append((seg_idx, row_idx))
        episodes = []
        for entries in grouped.values():
            entries.sort(key=lambda pair: pair[0])
            rows = [row_idx for _, row_idx in entries]
            episodes.append(rows)
            if len(rows) > 1:
                has_multi_segment = True
            next_v = 0.0
            next_adv = 0.0
            next_ret = 0.0
            for row_idx in reversed(rows):
                n_turns = int(layout.count[row_idx].item())
                for t in reversed(range(n_turns)):
                    v_t = float(value[row_idx, t].item())
                    r_t = float(reward[row_idx, t].item())
                    delta = r_t + gamma * next_v - v_t
                    next_adv = delta + gamma * lam * next_adv
                    next_ret = r_t + gamma * next_ret
                    advantage[row_idx, t] = next_adv
                    returns[row_idx, t] = next_ret
                    next_v = v_t

    # Whiten once per decision across all real turns in the rollout batch, before minibatching.
    samples = advantage[layout.valid]
    if samples.numel() > 0:
        advantage = ((advantage - samples.mean()) * torch.rsqrt(samples.var(unbiased=False) + 1e-8)).masked_fill(
            ~layout.valid, 0.0
        )

    if hasattr(data, 'meta_info') and isinstance(data.meta_info, dict):
        data.meta_info['cua_turn_explained_var'] = _explained_variance(value[layout.valid], returns[layout.valid])

    # Preserve exact episode-equal weighting across segmented episodes and DP padding rows.
    if has_multi_segment or has_padding:
        num_episodes = max(1, len(episodes))
        row_scale = torch.zeros(n_rows, device=device, dtype=torch.float32)
        for rows in episodes:
            ep_turns = sum(int(layout.count[r].item()) for r in rows)
            for r in rows:
                seg_turns = int(layout.count[r].item())
                row_scale[r] = (seg_turns / ep_turns) * (n_rows / num_episodes)
        advantage = advantage * row_scale[:, None]
        batch['turn_weights'] = layout.expand(row_scale[:, None].expand_as(value))

    batch['advantages'] = layout.expand(advantage)
    batch['returns'] = layout.expand(returns)
    batch['values'] = layout.expand(value)
    return data


@register_policy_loss('turn_ppo')
def turn_policy_loss(old_log_prob, log_prob, advantages, response_mask, loss_agg_mode, config,
                     rollout_is_weights=None):
    if rollout_is_weights is not None:
        raise ValueError('Turn-PPO expects on-policy rollouts without token importance weights')
    layout = TurnLayout(response_mask, allow_empty=True)
    if not layout.valid.any():
        zero = (log_prob * 0.0).sum()
        return zero, {'turn_clipfrac': 0.0, 'turns_per_episode': 0.0}
    log_ratio = layout.sum(log_prob.float() - old_log_prob.float(), layout.tokens)
    # The probability of a whole reply is the product of its conditional probabilities.
    # Bound the exponent for floating-point safety before the PPO clip.
    ratio = log_ratio.clamp(-20, 20).exp()
    clipped = ratio.clamp(1 - config.clip_ratio_low, 1 + config.clip_ratio_high)
    adv = layout.sum(advantages, layout.starts)
    surrogate = torch.minimum(ratio * adv, clipped * adv)
    loss = agg_loss(-surrogate, layout.valid, 'seq-mean-token-mean', **config.global_batch_info)
    real_counts = layout.count[layout.count > 0]
    return loss, {'turn_clipfrac': (ratio[layout.valid] != clipped[layout.valid]).float().mean().detach().item(),
                  'turns_per_episode': real_counts.float().mean().item() if real_counts.numel() else 0.0}


def turn_value_loss(model_output, data, dp_group=None):
    predictions = no_padding_2_padding(model_output['values'], data).float()
    select_keys = ['returns', 'response_mask']
    if 'turn_weights' in data.keys():
        select_keys.append('turn_weights')
    fields = data.select(*select_keys).to_padded_tensor()
    layout = TurnLayout(fields['response_mask'], allow_empty=True)
    if not layout.starts.any():
        zero = (predictions * 0.0).sum()
        return zero, {
            'critic/turn_value_loss': Metric(value=zero.detach(), aggregation=AggregationType.SUM),
            'critic/turn_explained_var': Metric(value=0.0, aggregation=AggregationType.MEAN),
        }
    # One state-value target per turn, equally weighted within each trajectory/episode.
    squared = 0.5 * (predictions - fields['returns']).square()
    if 'turn_weights' in fields.keys():
        squared = squared * fields['turn_weights'].float()
    loss = agg_loss(squared, layout.starts, 'seq-mean-token-mean',
                    dp_size=data['dp_size'], global_batch_size=data['global_batch_size'])
    explained = _explained_variance(predictions[layout.starts], fields['returns'][layout.starts])
    return loss, {
        'critic/turn_value_loss': Metric(value=loss.detach(), aggregation=AggregationType.SUM),
        'critic/turn_explained_var': Metric(value=explained, aggregation=AggregationType.MEAN),
    }
