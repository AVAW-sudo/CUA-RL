"""Run one native GPU PPO update with a small Qwen3-VL and two recorded desktop outcomes."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import threading

from ais_verl_ppo import ROOT, compose_config, final_actor


def tiny_checkpoint(source, output):
    import torch
    from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

    config = Qwen3VLConfig.from_pretrained(source)
    config.text_config.update(dict(hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, intermediate_size=256, head_dim=32))
    config.text_config.rope_scaling['mrope_section'] = [8, 4, 4]
    config.vision_config.update(dict(hidden_size=128, out_hidden_size=128, depth=2, num_heads=4,
                                     intermediate_size=256, deepstack_visual_indexes=[0, 1]))
    torch.manual_seed(42)
    Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(output)
    AutoProcessor.from_pretrained(source).save_pretrained(output)


def desktop_fixture(turns=1):
    from PIL import Image

    pixels = BytesIO()
    with Image.open(ROOT / 'case/2026-11-28/calc-freeze/frames/r0-s0.webp') as image:
        image.thumbnail((240, 180))
        image.save(pixels, 'PNG')
    url = 'data:image/png;base64,' + base64.b64encode(pixels.getvalue()).decode()

    remaining = {}

    class Controller(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/api/start_sample':
                sid = payload['custom_task']['index']
                remaining[sid] = turns
                content = [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': 'Freeze a row.'}]
                observation = {'messages': [{'role': 'user', 'content': content}], 'tools': []}
            elif self.path == '/api/interact':
                sid = self.headers['session_id']
                remaining[sid] -= 1
                if remaining[sid]:
                    observation = {'finish': False, 'messages': [{'role': 'user', 'content': [
                        {'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': 'Continue.'}]}]}
                else:
                    observation = {'finish': True, 'status': 'completed', 'reward': float(sid == 'task0'), 'messages': []}
            else:
                self.send_error(404)
                return
            body = json.dumps(observation).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('session_id', sid)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return ThreadingHTTPServer(('127.0.0.1', 0), Controller)


def verify_update(run, has_critic=True):
    import torch
    from safetensors import safe_open
    step = run / 'checkpoints/global_step_1'
    actor = final_actor(step, 1, has_critic=has_critic)
    with safe_open(str(run / 'model/model.safetensors'), framework='pt') as before, \
            safe_open(str(actor / 'model.safetensors'), framework='pt') as after:
        key = 'model.language_model.layers.0.self_attn.q_proj.weight'
        delta = after.get_tensor(key).float() - before.get_tensor(key).float()
        if not torch.isfinite(delta).all() or not delta.count_nonzero():
            raise RuntimeError('Exported actor has no finite policy update')
        print(f'Native verl smoke passed | max actor weight change {delta.abs().max().item():g} | {step}')


def main():
    import ray
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from verl_osworld_trainer import OSWorldGrpoTaskRunner, OSWorldTaskRunner, OSWorldTurnTaskRunner
    import yaml

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--turn-ppo', action='store_true')
    mode.add_argument('--grpo', action='store_true')
    parsed = parser.parse_args()
    algo = 'turn-ppo' if parsed.turn_ppo else 'grpo' if parsed.grpo else 'ppo'

    run = Path(tempfile.mkdtemp(prefix='cua-verl-smoke-'))
    print(f'Native verl {algo} smoke artifacts | {run}', flush=True)
    tiny_checkpoint(ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft', run / 'model')
    with desktop_fixture(2 if algo in ('turn-ppo', 'grpo') else 1) as controller:
        threading.Thread(target=controller.serve_forever, daemon=True).start()
        try:
            endpoint = f'http://127.0.0.1:{controller.server_port}/api'
            cfg = compose_config(['task0', 'task1'], run, run / 'model', endpoint, 1, 1, 1, True, algorithm=algo)
            cfg.trainer.logger = ['console']
            cfg.data.max_prompt_length, cfg.data.max_response_length = 256, 24
            rollout = cfg.actor_rollout_ref.rollout
            rollout.n, rollout.max_model_len, rollout.max_num_batched_tokens = (2 if algo == 'grpo' else 1), 280, 256
            if algo in ('turn-ppo', 'grpo'):
                cfg.data.max_response_length = 256
                rollout.max_model_len = 512
                agent_path = run / 'agent.yaml'
                agents = yaml.safe_load(agent_path.read_text())
                agents[0]['max_tokens_per_turn'] = 8
                agent_path.write_text(yaml.safe_dump(agents))
            rollout.gpu_memory_utilization = 0.28
            rollout.enforce_eager = True
            cfg.actor_rollout_ref.actor.use_dynamic_bsz = False
            cfg.critic.use_dynamic_bsz = False
            runtime = get_ppo_ray_runtime_env()
            runtime['env_vars'].update(PYTHONPATH=os.environ['PYTHONPATH'], WANDB_MODE='disabled')
            ray.init(address='local', include_dashboard=False, num_cpus=8, _temp_dir=str(run / 'ray'),
                     object_store_memory=750 * 2**20, runtime_env=runtime)
            if algo == 'turn-ppo':
                runner = OSWorldTurnTaskRunner()
            elif algo == 'grpo':
                runner = OSWorldGrpoTaskRunner()
            else:
                runner = OSWorldTaskRunner()
            runner.run(cfg)
            verify_update(run, has_critic=bool(cfg.critic.enable))
        finally:
            ray.shutdown()
            controller.shutdown()


if __name__ == '__main__':
    main()
