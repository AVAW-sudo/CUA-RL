"""Launch native verl PPO in the AIS job that owns the OSWorld controller."""
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
OVERLAY = ROOT.parents[1] / 'ENV/cua-verl-080-overlay'


def recipe(task_count, smoke):
    cfg = yaml.safe_load((ROOT / 'configs/verl-osworld-ppo.yaml').read_text())
    prompts = min(4 if smoke else cfg['data']['train_batch_size'], task_count)
    n = 4 if smoke else cfg['actor_rollout_ref']['rollout']['n']
    if smoke and prompts % 2:
        # Eight FSDP ranks require the repeated batch to divide evenly.
        prompts -= 1
    if prompts <= 0:
        raise ValueError('The eight-rank verl smoke run needs at least two reviewed tasks')
    cfg['data']['train_batch_size'] = prompts
    cfg['actor_rollout_ref']['rollout']['n'] = n
    if smoke:
        cfg['trainer'].update(total_training_steps=1, save_freq=1)
    return cfg


def plan(task_count, smoke):
    cfg = recipe(task_count, smoke)
    actor = cfg['actor_rollout_ref']['actor']
    critic = cfg['critic']
    return dict(backend='verl 0.8.0 RayPPOTrainer', model='THUDM-ScaleCUA-qwen3-vl-osworld-sft',
                advantage='gae', frontier=False, sampling='shuffle, seed 42',
                rollout_manager=cfg['actor_rollout_ref']['rollout']['agent']['agent_loop_manager_class'],
                prompts_per_step=cfg['data']['train_batch_size'], rollouts_per_prompt=cfg['actor_rollout_ref']['rollout']['n'],
                update_opportunities=cfg['trainer']['total_training_steps'], actor_epochs=actor['ppo_epochs'],
                actor_lr=actor['optim']['lr'], actor_clip=[actor['clip_ratio_low'], actor['clip_ratio_high']],
                critic='FSDP2 Qwen3-VL with a scalar value head', critic_epochs=critic['ppo_epochs'],
                critic_lr=critic['optim']['lr'], critic_clip=critic['cliprange_value'], gae=cfg['algorithm'],
                save_every=cfg['trainer']['save_freq'])


def compose_config(ids, directory, model, controller, nodes, gpus_per_node, slots, smoke):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    from verl.utils.config import validate_config

    settings = recipe(len(ids), smoke)
    settings['trainer'].update(nnodes=nodes, n_gpus_per_node=gpus_per_node, experiment_name=directory.name,
                               default_local_dir=str(directory / 'checkpoints'))
    task_path = directory / 'tasks.parquet'
    rows = [{'data_source': 'osworld', 'prompt': [{'role': 'user', 'content': task}],
             'extra_info': {'task_index': task, 'index': i}} for i, task in enumerate(ids)]
    pq.write_table(pa.Table.from_pylist(rows), task_path)
    settings['data'].update(train_files=[str(task_path)], val_files=[str(task_path)])
    # verl constructs a validation loader even when validation is disabled.
    # The prompt used by the policy comes from start_sample, together with the initial screenshot.
    pilot = json.loads((ROOT / 'configs/original-rl-pilot-pipeline.json').read_text())
    source = yaml.safe_load((ROOT / pilot['training_config']).read_text())
    workers = min(8, slots)
    agent = {'name': 'osworld', '_target_': 'verl_osworld_loop.OSWorldAgentLoop', 'controller': controller,
             'task_name': pilot['task_name'], 'task_kwargs': source['task']['task_kwargs'],
             'concurrency': max(1, slots // workers)}
    agent_path = directory / 'agent.yaml'
    agent_path.write_text(yaml.safe_dump([agent]))
    settings['actor_rollout_ref']['rollout']['agent'].update(agent_loop_config_path=str(agent_path), num_workers=workers)
    settings['actor_rollout_ref']['model']['path'] = str(model)
    settings['critic']['model']['path'] = str(model)
    with initialize_config_module(version_base=None, config_module='verl.trainer.config'):
        # verl 0.8 accepts the extension in AgentLoopConfig but omits it from the Hydra YAML.
        defaults = compose(config_name='ppo_trainer',
                           overrides=['++actor_rollout_ref.rollout.agent.agent_loop_manager_class=null'])
        cfg = OmegaConf.merge(defaults, settings)
    validate_config(cfg, use_reference_policy=True, use_critic=True)
    OmegaConf.save(cfg, directory / 'config.yaml', resolve=True)
    return cfg


def final_actor(step, world_size):
    from ais_bench import hf_export

    for role in ('actor', 'critic'):
        for rank in range(world_size):
            for component in ('model', 'optim', 'extra_state'):
                shard = step / role / f'{component}_world_size_{world_size}_rank_{rank}.pt'
                if not shard.is_file() or shard.stat().st_size == 0:
                    raise RuntimeError(f'Missing or empty verl checkpoint shard: {shard}')
    actor, _ = hf_export(step / 'actor')
    return actor


def main():
    import ray
    import torch
    from ais_bench import hf_export
    from ais_rl_job import local_controller
    from ais_vm_check import save
    from rl_tracking import configure_tracking
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from verl_osworld_trainer import OSWorldTaskRunner

    if importlib.metadata.version('verl') != '0.8.0':
        raise RuntimeError('The OSWorld Agent Loop requires verl 0.8.0')
    ids = json.loads(Path(os.environ['CUA_GRPO_TRAIN_INDICES']).read_text())
    smoke = os.getenv('CUA_PPO_SMOKE') == '1'
    distributed = os.getenv('CUA_DISTRIBUTED_RUN')
    nodes, per_node = (8, 1) if distributed else (1, 8)
    if torch.cuda.device_count() != per_node:
        raise RuntimeError(f'Expected {per_node} visible GPU(s) in this AIS process')
    model = Path(os.getenv('CUA_MODEL_DIR', ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'))
    hf_export(model)
    endpoint = os.getenv('CUA_CONTROLLER_URL')
    if not endpoint:
        endpoint = local_controller(Path(os.environ['CUA_LOCAL_DESKTOP_DIR']))
    slots = nodes * int(os.getenv('CUA_RL_DESKTOPS_PER_RANK', '2'))
    parent = Path(os.getenv('CUA_CHECKPOINT_DIR', ROOT / 'runs/ais'))
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='verl-ppo-smoke-' if smoke else 'verl-ppo-', dir=parent)).resolve()
    directory.chmod(0o755)
    cfg = compose_config(ids, directory, model, endpoint, nodes, per_node, slots, smoke)
    report = directory / 'training.json'
    result = dict(passed=False, backend='verl', stage='startup', manifest=str(Path(os.environ['CUA_GRPO_TRAIN_INDICES']).with_name('reviewed.jsonl')))
    save(report, result)
    if distributed:
        save(Path(distributed) / 'trainer.json', {'report': str(report), 'config': str(directory / 'config.yaml')})
    print(f'Native verl PPO | {nodes} x {per_node} GPUs | {len(ids)} reviewed tasks | {directory}', flush=True)
    runtime = get_ppo_ray_runtime_env()
    runtime['env_vars'].update(PYTHONPATH=os.environ['PYTHONPATH'], TOKENIZERS_PARALLELISM='false')
    try:
        ray.init(address=os.environ.get('CUA_RAY_ADDRESS', 'local'), runtime_env=runtime)
        configure_tracking(ROOT, directory / 'wandb', {})
        os.environ['WANDB_ENTITY'] = 'wangjing07'
        result['stage'] = 'training'
        save(report, result)
        OSWorldTaskRunner().run(cfg)
        final = directory / 'checkpoints' / f'global_step_{cfg.trainer.total_training_steps}'
        hf = final_actor(final, nodes * per_node)
        result.update(passed=True, stage='finished', final_checkpoint=str(hf))
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        save(report, result)
        ray.shutdown()


if __name__ == '__main__':
    main()
