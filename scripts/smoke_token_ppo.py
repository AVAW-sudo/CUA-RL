"""One-GPU integration test with the local ScaleCUA SFT and two real desktop screenshots."""
import json
from pathlib import Path
import tempfile

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from agentrl.trainer.algorithms.loss_funcs import ppo_loss
from ais_reviewed_grpo import ROOT, training_config
from cua_ppo import TokenCritic, reference_loss


def main():
    config = training_config(ROOT, json.loads((ROOT / 'configs/original-rl-pilot-pipeline.json').read_text()), 'ppo')
    model_dir = ROOT.parent.parent / 'MODEL' / Path(config['model_path']).name
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16, device_map='cuda',
                                                            attn_implementation='sdpa', local_files_only=True)
    model.requires_grad_(False).eval()
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    case = ROOT / 'case/2026-11-28/calc-freeze'
    critic = TokenCritic(config)
    inputs, episodes, features = [], [], []
    torch.manual_seed(42)
    with torch.no_grad():
        for trial, fixture_reward in enumerate((0., 1.)):
            img = Image.open(case / f'frames/r{trial}-s0.webp').convert('RGB')
            img.thumbnail((448, 320))
            history = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Freeze the first row and first two columns.'}]}]
            prompt = processor.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
            batch = processor(text=[prompt], images=[img], return_tensors='pt').to('cuda')
            ids = batch['input_ids']
            prompt_len = ids.shape[-1]
            vision = {k: batch[k] for k in ('pixel_values', 'image_grid_thw')}
            # Collect exact behavior probabilities at temperature 0.8 under a fixed policy.
            sampled = []
            for _ in range(4):
                logits = model(input_ids=ids, **vision, use_cache=False, logits_to_keep=1).logits[:, -1].float()
                log_p = (logits / config['loss']['temperature']).log_softmax(dim=-1)
                token = log_p.exp().multinomial(1)
                sampled.append(log_p.gather(1, token).item())
                ids = torch.cat([ids, token], dim=1)
            mask = torch.zeros_like(ids)
            mask[:, prompt_len:] = 1
            raw = model(input_ids=ids, **vision, use_cache=False).logits.float()
            _, metrics = reference_loss(raw, {'input_ids': ids, 'loss_mask': mask}, config['loss'], config['critic']['feature_width'])
            old = torch.zeros_like(ids, dtype=torch.float)
            old[:, prompt_len:] = torch.tensor(sampled, device=ids.device)
            episodes.append([{'loss_mask': mask.cpu(), 'loss_tokens': 4, 'reward': fixture_reward}])
            features.append(metrics['critic_features'].cpu())
            inputs.append((ids, vision, mask, old, metrics['log_prob']))
    critic_metrics = critic.update(episodes, features, lambda v: v)
    # Restrict the test optimizer to one real layer and use a visible BF16 step.
    norm = model.model.language_model.norm.weight
    norm.requires_grad_(True)
    initial = norm.detach().clone()
    opt = torch.optim.AdamW([norm], lr=0.01, weight_decay=0)
    losses = []
    for _ in range(config['actor_epochs']):
        opt.zero_grad()
        epoch_loss = 0.
        for episode, (ids, vision, mask, old, ref) in zip(episodes, inputs):
            logits = model(input_ids=ids, **vision, use_cache=False).logits.float()
            loss, _ = ppo_loss(logits, {'input_ids': ids, 'loss_mask': mask, 'rollout_log_prob': old,
                                        'advantages': episode[0]['advantages'].cuda(), 'ref_log_prob': ref}, config['loss'])
            (loss / len(inputs)).backward()
            epoch_loss += float(loss.detach()) / len(inputs)
        assert torch.isfinite(norm.grad).all() and norm.grad.abs().max() > 0
        opt.step()
        losses.append(epoch_loss)
    delta = (norm - initial).abs().max().item()
    assert delta > 0 and critic_metrics['grad_norm'] > 0 and all(torch.isfinite(torch.tensor(losses)))
    with tempfile.TemporaryDirectory() as tmp:
        critic.save(tmp)
        restored = TokenCritic(config)
        restored.load(tmp)
        assert all(torch.equal(p, q) for p, q in zip(critic.head.parameters(), restored.head.parameters()))
    print(json.dumps({'passed': True, 'test': 'two recorded screenshots, four sampled tokens each, fixture rewards',
                      'model': model_dir.name, 'actor_max_parameter_change': delta, 'actor_losses': losses,
                      'critic': critic_metrics, 'critic_checkpoint_roundtrip': True}))


if __name__ == '__main__':
    main()
