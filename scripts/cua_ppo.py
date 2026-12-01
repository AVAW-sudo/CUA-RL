"""On-policy token PPO for the SCALE-CUA custom visual trajectory loop."""
import math
from pathlib import Path

import torch
from torch import nn


def prefix_features(logits, mask, width, rank=0, world=1):
    """One contiguous slice of the vocabulary on each TP rank. Position t-1 predicts t."""
    shard = logits.shape[-1]
    if logits.shape[:2] != mask.shape or mask.shape[0] != 1 or mask[0, 0]:
        raise ValueError('Expected one unpadded segment with an unscored first token')
    if not 0 < width <= shard * world:
        raise ValueError('Invalid critic feature width')
    anchors = torch.arange(width, device=logits.device) * (world * shard) // width
    local = (anchors >= rank * shard) & (anchors < (rank + 1) * shard)
    columns = logits[0, :-1].index_select(-1, anchors[local] - rank * shard)
    selected = columns[mask[0, 1:].bool()]
    features = selected.new_zeros((len(selected), width))
    features[:, local] = selected
    return features


def reference_loss(output, model_inputs, config, width, use_megatron=False, cp_rank=0, cp_world_size=1):
    """Reuse the frozen reference's causal multimodal forward for KL and value inputs."""
    from agentrl.trainer.algorithms.loss_funcs import log_prob_loss
    if cp_world_size != 1:
        raise ValueError('PPO reference features require context parallel size 1')
    rank, world = 0, 1
    if use_megatron:
        from megatron.core import mpu
        rank, world = mpu.get_tensor_model_parallel_rank(), mpu.get_tensor_model_parallel_world_size()
    logits = output['logits'] if isinstance(output, dict) else output
    features = prefix_features(logits.detach(), model_inputs['loss_mask'], width, rank, world)
    if world > 1:
        torch.distributed.all_reduce(features, group=mpu.get_tensor_model_parallel_group())
    loss, stats = log_prob_loss(output, model_inputs, config, use_megatron, cp_rank, cp_world_size)
    stats['critic_features'] = features.to(torch.bfloat16)
    return loss, stats


def complete_prompt_batch(indices, pool_size, requested, rng):
    # Upstream samples the random fraction outside the top 3*batch_size.
    # Small custom manifests can exhaust that pool and leave the trainer waiting.
    if len(indices) == requested:
        return indices
    if requested > pool_size:
        raise ValueError("PPO batch size exceeds the reviewed prompt pool")
    used = set(indices)
    remaining = [i for i in range(pool_size) if i not in used]
    extra = torch.randperm(len(remaining), generator=rng)[:requested - len(indices)]
    return [*indices, *(remaining[i] for i in extra.tolist())]


def valid_trajectories(batch, expected):
    if len(batch) != expected:
        raise RuntimeError(f'PPO expected {expected} completed attempts, received {len(batch)}')
    valid = []
    for episode in batch:
        pieces = [p for p in episode or [] if p['loss_tokens'] > 0]
        if pieces and all(p.get('multi_modal_inputs', {}).get('pixel_values') is not None for p in pieces):
            valid.append(pieces)
    return valid


def episode_gae(values, reward, gamma, lam):
    """GAE over sampled tokens, including transitions between visual segments."""
    old = values.tolist()
    result = [0.] * len(old)
    future_value, advantage = 0., 0.
    for t in reversed(range(len(old))):
        delta = (reward if t == len(old) - 1 else 0.) + gamma * future_value - old[t]
        advantage = delta + gamma * lam * advantage
        result[t] = advantage
        future_value = old[t]
    return values.new_tensor(result)


class TokenCritic:
    def __init__(self, config):
        self.cfg = cfg = config['critic']
        self.gamma, self.lam = config['advantage']['gamma'], config['advantage']['lam']
        self.rng = torch.Generator().manual_seed(cfg['seed'])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg['seed'])
            self.head = nn.Sequential(nn.LayerNorm(cfg['feature_width']), nn.Linear(cfg['feature_width'], cfg['hidden_size']),
                                      nn.Tanh(), nn.Linear(cfg['hidden_size'], 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=cfg['lr'])

    def save(self, directory, sampler_rng=None):
        path = Path(directory) / 'critic.pt'
        staging = path.with_suffix('.tmp')
        torch.save({'model': self.head.state_dict(), 'optimizer': self.optimizer.state_dict(),
                    'rng': self.rng.get_state(),
                    'sampler_rng': sampler_rng.get_state() if sampler_rng is not None else None}, staging)
        staging.replace(path)

    def load(self, directory, sampler_rng=None):
        state = torch.load(Path(directory) / 'critic.pt', map_location='cpu', weights_only=True)
        self.head.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.rng.set_state(state['rng'])
        if sampler_rng is not None:
            sampler_rng.set_state(state['sampler_rng'])

    def update(self, episodes, features, resolve):
        # Reference metrics are sorted by segment index, with DP padding omitted.
        pieces = [piece for episode in episodes for piece in episode]
        if len(features) != len(pieces):
            raise ValueError('Reference output count differs from PPO segment count')
        blocks = []
        masks = []
        resolved = resolve(features)
        action_masks = resolve([p['loss_mask'] for p in pieces])
        for piece, block, action_mask in zip(pieces, resolved, action_masks, strict=True):
            mask = action_mask.bool()
            if block.shape != (piece['loss_tokens'], self.cfg['feature_width']) or int(mask.sum()) != len(block):
                raise ValueError('Reference features and sampled tokens disagree')
            blocks.append(block)
            masks.append(mask)
        x = torch.cat(blocks)
        size = self.cfg['minibatch_tokens']
        with torch.no_grad():
            old = torch.cat([self.head(chunk.float()).flatten() for chunk in x.split(size)])
        advantages, offset = [], 0
        for episode in episodes:
            length = sum(p['loss_tokens'] for p in episode)
            reward = float(episode[-1]['reward'])
            if not math.isfinite(reward):
                raise ValueError('Non-finite terminal reward')
            advantages.append(episode_gae(old[offset:offset + length], reward, self.gamma, self.lam))
            offset += length
        adv = torch.cat(advantages)
        targets = old + adv
        if not torch.isfinite(targets).all():
            raise ValueError('Non-finite PPO value targets')
        normalized = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
        for piece, mask, tokens in zip(pieces, masks, normalized.split([len(b) for b in blocks])):
            piece['advantages'] = torch.zeros(mask.shape).masked_scatter_(mask, tokens)
        loss_sum, weight, max_norm = 0., 0, 0.
        for _ in range(self.cfg['epochs']):
            for idx in torch.randperm(len(x), generator=self.rng).split(size):
                pred = self.head(x[idx].float()).flatten()
                clipped = old[idx] + (pred - old[idx]).clamp(-self.cfg['value_clip'], self.cfg['value_clip'])
                loss = 0.5 * torch.maximum((pred - targets[idx]).square(), (clipped - targets[idx]).square()).mean()
                self.optimizer.zero_grad()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.head.parameters(), self.cfg['grad_clip'], error_if_nonfinite=True)
                self.optimizer.step()
                loss_sum += loss.item() * len(idx)
                weight += len(idx)
                max_norm = max(max_norm, float(norm))
        var = targets.var(unbiased=False).item()
        metrics = {'loss': loss_sum / weight, 'grad_norm': max_norm, 'value_mean_before': old.mean().item(),
                   'target_std': math.sqrt(var), 'action_tokens': len(x), 'adv_std_before': adv.std(unbiased=False).item()}
        if var > 1e-10:
            metrics['explained_variance_before'] = 1 - (targets - old).var(unbiased=False).item() / var
        return metrics
