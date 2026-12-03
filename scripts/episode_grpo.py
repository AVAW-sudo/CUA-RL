"""Episode-level GRPO advantage normalization for both AgentRL and verl multi-segment trajectories."""
from collections import defaultdict
import os

import numpy as np
import torch


def _segment_scalar_advantage(adv_tensor, loss_mask):
    mask = loss_mask.bool()
    if mask.any():
        return adv_tensor[mask].float().mean().item()
    return 0.0


def wrap_agentrl_episode_grpo(orig_compute_advantage):
    """Wrap AgentRL's compute_advantage so each episode counts once in group mean/std.

    Upstream AgentRL flattens visual-context segments before compute_advantage,
    counting a multi-segment rollout once per segment in its group statistics.
    Deduplicating by rollout uid preserves exact upstream return structure while
    eliminating segment-count length bias.
    """
    def compute_episode_advantage(data, *args, **kwargs):
        adv_estimator = kwargs.get('adv_estimator', 'grpo')
        if adv_estimator != 'grpo' or not data or not all('uid' in item and 'group_id' in item for item in data):
            return orig_compute_advantage(data, *args, **kwargs)

        reps = []
        rep_index = {}
        for item in data:
            uid = item['uid']
            if uid not in rep_index:
                rep_index[uid] = len(reps)
                reps.append(item)
        if len(reps) == len(data):
            return orig_compute_advantage(data, *args, **kwargs)

        rep_advs = orig_compute_advantage(reps, *args, **kwargs)
        episode_scalars = {}
        episode_ret_scalars = {}
        for rep, adv_dict in zip(reps, rep_advs):
            uid = rep['uid']
            episode_scalars[uid] = _segment_scalar_advantage(adv_dict['advantages'], rep['loss_mask'])
            if 'returns' in adv_dict:
                episode_ret_scalars[uid] = _segment_scalar_advantage(adv_dict['returns'], rep['loss_mask'])

        outputs = []
        for item in data:
            uid = item['uid']
            rep_dict = rep_advs[rep_index[uid]]
            mask = item['loss_mask'].to(dtype=rep_dict['advantages'].dtype, device=rep_dict['advantages'].device)
            entry = dict(rep_dict)
            entry['advantages'] = mask * episode_scalars[uid]
            if 'returns' in rep_dict:
                ret_mask = item['loss_mask'].to(dtype=rep_dict['returns'].dtype, device=rep_dict['returns'].device)
                entry['returns'] = ret_mask * episode_ret_scalars[uid]
            outputs.append(entry)
        return outputs

    return compute_episode_advantage


@torch.no_grad()
def compute_episode_grpo_advantage(
    data,
    adv_estimator,
    norm_adv_by_std_in_grpo=True,
    episode_weight=None,
    **kwargs,
):
    """Compute episode-level GRPO advantages in verl across multi-segment trajectories and DP padding.

    Each real episode (unique cua_episode_uid, excluding cua_is_padding rows) counts
    exactly once in its prompt group's (uid) reward mean/std, regardless of how many
    visual-context segments the episode produced.

    By default every sampled action token receives its episode's unscaled advantage.
    When ``episode_weight`` is True (opt in with ``CUA_GRPO_EPISODE_WEIGHT=1``),
    each episode's token advantages are scaled by ``mean_ep_tokens / ep_tokens`` so
    that under verl's ``token-mean`` loss aggregation every real episode receives
    equal gradient weight regardless of trajectory length (preventing 50-turn failed
    episodes from dominating 10-turn successes by 4-5x).
    """
    if adv_estimator not in ('episode_grpo', 'grpo'):
        raise ValueError(f'Unexpected estimator for episode GRPO: {adv_estimator}')

    batch = data.batch
    non_tensor = data.non_tensor_batch
    response_mask = batch['response_mask'].bool()
    n_rows = response_mask.shape[0]

    is_padding = non_tensor.get('cua_is_padding')
    if is_padding is None:
        is_padding = np.zeros(n_rows, dtype=bool)
    else:
        is_padding = np.asarray(is_padding, dtype=bool)

    prompt_uids = non_tensor.get('uid')
    if prompt_uids is None:
        raise ValueError('Missing prompt group uid in non_tensor_batch for episode GRPO')

    episode_uids = non_tensor.get('cua_episode_uid')
    if episode_uids is None:
        episode_uids = np.array([f'row-{i}' for i in range(n_rows)], dtype=object)

    tree_uids = non_tensor.get('cua_tree_uid')
    episode_rewards_arr = non_tensor.get('cua_episode_reward')
    row_scores = batch['token_level_rewards'].float().sum(dim=-1).cpu().tolist()
    row_token_counts = response_mask.sum(dim=-1).cpu().tolist()

    # Collect unique real episodes and verify group/tree ID integrity.
    episode_rows = defaultdict(list)
    episode_group = {}
    episode_tree = {}
    episode_reward = {}
    episode_tokens = defaultdict(int)
    for idx in range(n_rows):
        if is_padding[idx]:
            continue
        gid = prompt_uids[idx]
        if gid is None or (isinstance(gid, str) and not gid.strip()):
            raise ValueError(f'Missing prompt group uid on non-padding row {idx}')
        ep_uid = episode_uids[idx]
        if ep_uid is None or (isinstance(ep_uid, str) and not ep_uid.strip()):
            raise ValueError(f'Missing episode uid on non-padding row {idx}')
        if ep_uid in episode_group and episode_group[ep_uid] != gid:
            raise ValueError(f'Episode {ep_uid!r} spans conflicting prompt groups: {episode_group[ep_uid]!r} vs {gid!r}')
        if tree_uids is not None:
            tid = tree_uids[idx]
            if tid is None or (isinstance(tid, str) and not tid.strip()):
                raise ValueError(f'Missing tree uid on non-padding row {idx}')
            if ep_uid in episode_tree and episode_tree[ep_uid] != tid:
                raise ValueError(f'Episode {ep_uid!r} spans conflicting tree ids: {episode_tree[ep_uid]!r} vs {tid!r}')
            episode_tree[ep_uid] = tid

        episode_rows[ep_uid].append(idx)
        episode_group[ep_uid] = gid
        episode_tokens[ep_uid] += int(row_token_counts[idx])
        if episode_rewards_arr is not None and episode_rewards_arr[idx] is not None:
            episode_reward[ep_uid] = float(episode_rewards_arr[idx])
        else:
            episode_reward[ep_uid] = episode_reward.get(ep_uid, 0.0) + float(row_scores[idx])

    group_episodes = defaultdict(list)
    for ep_uid, gid in episode_group.items():
        group_episodes[gid].append(ep_uid)

    episode_adv = {}
    zero_var_groups = 0
    for gid, ep_list in group_episodes.items():
        rewards = torch.tensor([episode_reward[e] for e in ep_list], dtype=torch.float32)
        mean = rewards.mean()
        if len(ep_list) == 1:
            std = torch.tensor(1.0, dtype=torch.float32)
            zero_var_groups += 1
        else:
            std = rewards.std(unbiased=True)
            if std.item() < 1e-6:
                zero_var_groups += 1
        for ep_uid, r in zip(ep_list, rewards):
            if len(ep_list) == 1 or std.item() < 1e-6:
                episode_adv[ep_uid] = 0.0
            elif norm_adv_by_std_in_grpo:
                episode_adv[ep_uid] = ((r - mean) / (std + 1e-6)).item()
            else:
                episode_adv[ep_uid] = (r - mean).item()

    if episode_weight is None:
        episode_weight = os.getenv('CUA_GRPO_EPISODE_WEIGHT', '').strip().lower() not in ('', '0', 'false', 'no', 'off')

    active_ep_tokens = [tok for tok in episode_tokens.values() if tok > 0]
    total_action_tokens = sum(active_ep_tokens)
    mean_ep_tokens = (total_action_tokens / len(active_ep_tokens)) if active_ep_tokens else 0.0

    advantages = torch.zeros_like(batch['token_level_rewards'], dtype=torch.float32)
    returns = torch.zeros_like(batch['token_level_rewards'], dtype=torch.float32)
    pos_tokens = 0
    neg_tokens = 0
    pos_ep_lengths = []
    neg_ep_lengths = []
    for ep_uid, rows in episode_rows.items():
        raw_adv = episode_adv[ep_uid]
        ep_tok = episode_tokens[ep_uid]
        if raw_adv > 0.0:
            pos_tokens += ep_tok
            pos_ep_lengths.append(ep_tok)
        elif raw_adv < 0.0:
            neg_tokens += ep_tok
            neg_ep_lengths.append(ep_tok)

        scale = (mean_ep_tokens / ep_tok) if (episode_weight and ep_tok > 0 and mean_ep_tokens > 0.0) else 1.0
        adv_val = raw_adv * scale
        ret_val = episode_reward[ep_uid]
        for idx in rows:
            mask = response_mask[idx]
            advantages[idx, mask] = adv_val
            returns[idx, mask] = ret_val

    batch['advantages'] = advantages
    batch['returns'] = returns
    if hasattr(data, 'meta_info') and isinstance(data.meta_info, dict):
        num_groups = max(1, len(group_episodes))
        denom = max(1, total_action_tokens)
        data.meta_info['cua_grpo_zero_var_group_frac'] = zero_var_groups / num_groups
        data.meta_info['cua_grpo_effective_token_frac'] = (pos_tokens + neg_tokens) / denom
        data.meta_info['cua_grpo_pos_token_frac'] = pos_tokens / denom
        data.meta_info['cua_grpo_neg_token_frac'] = neg_tokens / denom
        data.meta_info['cua_grpo_pos_ep_tokens_mean'] = float(np.mean(pos_ep_lengths)) if pos_ep_lengths else 0.0
        data.meta_info['cua_grpo_neg_ep_tokens_mean'] = float(np.mean(neg_ep_lengths)) if neg_ep_lengths else 0.0
    return data
