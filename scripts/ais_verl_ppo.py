"""Launch native verl PPO, Turn-PPO, or episode-level GRPO in the AIS job that owns the OSWorld controller."""
import json
import os
from pathlib import Path
import tempfile

import yaml

from ais_distributed_rl import desktop_allocation, total_desktop_slots

ROOT = Path(__file__).resolve().parents[1]
VERL_SOURCE = ROOT / 'third_party/verl'
OVERLAY = ROOT.parents[1] / 'ENV/cua-verl-080-overlay'


def _resolve_algorithm(algorithm, turn_ppo):
    if algorithm is not None:
        if algorithm not in ('ppo', 'turn-ppo', 'grpo'):
            raise ValueError(f'Unsupported verl algorithm: {algorithm}')
        return algorithm
    return 'turn-ppo' if turn_ppo else 'ppo'


def _env_flag(name, default):
    raw = os.getenv(name)
    if raw is None or raw == '':
        return default
    return raw.strip().lower() not in ('0', 'false', 'no', 'off')


def recipe(task_count, smoke, *, timing_trial=False, turn_ppo=False, algorithm=None):
    algo = _resolve_algorithm(algorithm, turn_ppo)
    cfg = yaml.safe_load((ROOT / 'configs/verl-osworld-ppo.yaml').read_text())
    cfg['trainer']['balance_batch'] = True
    if algo == 'turn-ppo':
        cfg['algorithm']['adv_estimator'] = 'turn_gae'
        # Turn-level GAE spans 10-50 decisions (not thousands of tokens); lam=0.95 preserves
        # local credit at value jumps instead of collapsing to Monte Carlo R - V(s_t).
        cfg['algorithm']['lam'] = 0.95
        cfg['actor_rollout_ref']['actor']['policy_loss'] = {'loss_mode': 'turn_ppo'}
        # HFModelConfig imports this in the actor process before its first PPO update.
        cfg['actor_rollout_ref']['model']['external_lib'] = 'verl_turn_ppo'
    elif algo == 'grpo':
        cfg['critic']['enable'] = False
        cfg['algorithm']['adv_estimator'] = 'episode_grpo'
        cfg['algorithm']['rollout_correction'] = {
            'bypass_mode': True, 'loss_type': 'ppo_clip', 'rollout_is': None, 'rollout_rs': None,
        }
        cfg['actor_rollout_ref']['actor']['policy_loss'] = {'loss_mode': 'vanilla'}
        cfg['actor_rollout_ref']['actor']['loss_agg_mode'] = 'token-mean'
        cfg['actor_rollout_ref']['actor']['clip_ratio_low'] = 0.2
        cfg['actor_rollout_ref']['actor']['clip_ratio_high'] = 0.28
        cfg['actor_rollout_ref']['actor']['clip_ratio_c'] = 3.0
        cfg['actor_rollout_ref']['rollout']['logprobs_mode'] = 'processed_logprobs'
        cfg['actor_rollout_ref']['actor']['ppo_epochs'] = 1
        cfg['actor_rollout_ref']['actor']['freeze_vision_tower'] = True
        # No critic in GRPO: give vLLM more A100 VRAM for larger KV / prefix cache capacity.
        cfg['actor_rollout_ref']['rollout']['gpu_memory_utilization'] = 0.72

    if _env_flag('CUA_VLLM_ENFORCE_EAGER', False):
        cfg['actor_rollout_ref']['rollout']['enforce_eager'] = True
    if os.getenv('CUA_VLLM_GPU_MEM_UTIL'):
        cfg['actor_rollout_ref']['rollout']['gpu_memory_utilization'] = float(os.environ['CUA_VLLM_GPU_MEM_UTIL'])
    if not _env_flag('CUA_DYNAMIC_BSZ', True):
        cfg['actor_rollout_ref']['actor']['use_dynamic_bsz'] = False
        cfg['critic']['use_dynamic_bsz'] = False
    if os.getenv('CUA_MAX_CKPT_TO_KEEP'):
        keep = max(1, int(os.environ['CUA_MAX_CKPT_TO_KEEP']))
        cfg['trainer']['max_actor_ckpt_to_keep'] = keep
        cfg['trainer']['max_critic_ckpt_to_keep'] = keep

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
    elif timing_trial:
        cfg['trainer'].update(total_training_steps=3, save_freq=3)
    return cfg


def plan(task_count, smoke, *, timing_trial=False, turn_ppo=False, algorithm=None):
    algo = _resolve_algorithm(algorithm, turn_ppo)
    cfg = recipe(task_count, smoke, timing_trial=timing_trial, algorithm=algo)
    actor = cfg['actor_rollout_ref']['actor']
    rollout = cfg['actor_rollout_ref']['rollout']
    critic = cfg['critic']
    ranks = int(os.getenv('WORLD_SIZE', '8'))
    slots = total_desktop_slots(ranks)
    per_rank = [desktop_allocation(r, ranks) for r in range(ranks)]
    result = dict(
        backend='verl 0.8.0 RayPPOTrainer',
        algorithm=algo,
        model='THUDM-ScaleCUA-qwen3-vl-osworld-sft',
        advantage=cfg['algorithm']['adv_estimator'],
        frontier=False,
        sampling='shuffle, seed 42',
        logger=cfg['trainer']['logger'],
        wandb_project=cfg['trainer']['project_name'],
        resume_mode=cfg['trainer'].get('resume_mode', 'disable'),
        run_dir=os.getenv('CUA_VERL_RUN_DIR') or None,
        desktop_slots=slots,
        desktops_per_rank_layout=per_rank,
        global_work_stealing_dispatch=True,
        visual_context_segmentation={'images_to_keep': 5, 'min_removal_threshold': 5},
        lazy_pixel_values=True,
        fast_analytic_image_grid_thw=True,
        actor_freeze_vision_tower=bool(actor.get('freeze_vision_tower', False)),
        dynamic_bsz=bool(actor.get('use_dynamic_bsz', False)),
        vllm_enforce_eager=bool(rollout.get('enforce_eager', False)),
        vllm_gpu_memory_utilization=rollout.get('gpu_memory_utilization'),
        vllm_limit_images=rollout.get('limit_images'),
        policy_loss=actor.get('policy_loss', {}).get('loss_mode', 'vanilla'),
        rollout_manager=rollout['agent']['agent_loop_manager_class'],
        prompts_per_step=cfg['data']['train_batch_size'],
        rollouts_per_prompt=rollout['n'],
        update_opportunities=cfg['trainer']['total_training_steps'],
        actor_epochs=actor['ppo_epochs'],
        actor_lr=actor['optim']['lr'],
        actor_clip=[actor['clip_ratio_low'], actor['clip_ratio_high']],
        save_every=cfg['trainer']['save_freq'],
        save_intermediate_hf=_env_flag('CUA_SAVE_INTERMEDIATE_HF', True),
    )
    if algo == 'grpo':
        result.update(
            old_log_prob_source='rollout_log_probs',
            rollout_correction=cfg['algorithm']['rollout_correction'],
            rollout_logprobs_mode=rollout['logprobs_mode'],
            loss_agg_mode=actor['loss_agg_mode'],
            grpo_episode_equal_weight=_env_flag('CUA_GRPO_EPISODE_WEIGHT', False),
        )
    if algo in ('turn-ppo', 'grpo'):
        result['wandb_mode'] = os.getenv('WANDB_MODE', 'online')
    if critic.get('enable', True):
        result.update(
            critic='FSDP2 Qwen3-VL with a scalar value head (frozen ViT)',
            critic_epochs=critic['ppo_epochs'],
            critic_lr=critic['optim']['lr'],
            critic_clip=None if algo == 'turn-ppo' else critic['cliprange_value'],
            gae=cfg['algorithm'],
            critic_target='discounted return per turn' if algo == 'turn-ppo' else 'token GAE return',
        )
    else:
        result['critic'] = None
    return result


def compose_config(ids, directory, model, controller, nodes, gpus_per_node, slots, smoke, *,
                   timing_trial=False, turn_ppo=False, algorithm=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf, open_dict
    from verl.utils.config import validate_config

    algo = _resolve_algorithm(algorithm, turn_ppo)
    settings = recipe(len(ids), smoke, timing_trial=timing_trial, algorithm=algo)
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
    task_cfg = source['task']
    agent = {
        'name': 'osworld',
        '_target_': 'verl_osworld_loop.OSWorldAgentLoop',
        'controller': controller,
        'task_name': pilot['task_name'],
        'task_kwargs': task_cfg['task_kwargs'],
        'concurrency': max(1, (slots + workers - 1) // workers),
        'global_dispatch': True,
        'global_slots': int(slots),
        'images_to_keep': int(task_cfg.get('images_to_keep', 5)),
        'min_removal_threshold': int(task_cfg.get('min_removal_threshold', 5)),
    }
    agent_path = directory / 'agent.yaml'
    agent_path.write_text(yaml.safe_dump([agent]))
    settings['actor_rollout_ref']['rollout']['agent'].update(agent_loop_config_path=str(agent_path), num_workers=workers)
    settings['actor_rollout_ref']['model']['path'] = str(model)
    settings['critic']['model']['path'] = str(model)
    with initialize_config_module(version_base=None, config_module='verl.trainer.config'):
        # Both fields exist on verl 0.8's dataclasses but are absent from its Hydra defaults.
        cfg = compose(config_name='ppo_trainer', overrides=[
            '++actor_rollout_ref.rollout.agent.agent_loop_manager_class=null',
            '++actor_rollout_ref.rollout.limit_images=null',
        ])
        # The engine accepts its own options in this dict. Keep the surrounding schema strict.
        with open_dict(cfg.actor_rollout_ref.rollout.engine_kwargs.vllm):
            cfg.merge_with(settings)
    validate_config(cfg, use_reference_policy=True, use_critic=bool(cfg.critic.enable))
    OmegaConf.save(cfg, directory / 'config.yaml', resolve=True)
    return cfg


def final_actor(step, world_size, has_critic=True):
    from ais_bench import hf_export

    roles = ('actor', 'critic') if has_critic else ('actor',)
    for role in roles:
        for rank in range(world_size):
            for component in ('model', 'optim', 'extra_state'):
                shard = step / role / f'{component}_world_size_{world_size}_rank_{rank}.pt'
                if not shard.is_file() or shard.stat().st_size == 0:
                    raise RuntimeError(f'Missing or empty verl checkpoint shard: {shard}')
    actor, _ = hf_export(step / 'actor')
    return actor


def main(check_config=False):
    import verl
    if Path(verl.__file__).resolve() != (VERL_SOURCE / 'verl/__init__.py').resolve():
        raise RuntimeError(f'Expected the verl submodule at {VERL_SOURCE}, loaded {verl.__file__}')

    from ais_bench import hf_export
    from ais_vm_check import save

    ids = json.loads(Path(os.environ['CUA_GRPO_TRAIN_INDICES']).read_text())
    smoke = os.getenv('CUA_PPO_SMOKE') == '1'
    timing_trial = os.getenv('CUA_PPO_TIMING_TRIAL') == '1'
    distributed = os.getenv('CUA_DISTRIBUTED_RUN')
    nodes, per_node = (8, 1) if distributed else (1, 8)
    model = Path(os.getenv('CUA_MODEL_DIR', ROOT.parents[1] / 'MODEL/THUDM-ScaleCUA-qwen3-vl-osworld-sft'))
    algo = _resolve_algorithm(os.getenv('CUA_RL_ALGORITHM', 'ppo'), False)
    slots = total_desktop_slots(nodes)
    if slots < 1:
        raise ValueError(f'Invalid total desktop slots: {slots}')
    if algo in ('turn-ppo', 'grpo') and not smoke and os.getenv('WANDB_MODE') != 'online':
        raise ValueError(f'The {algo} job requires online W&B (set WANDB_MODE=online)')

    def compose_job(directory, endpoint):
        return compose_config(ids, directory, model, endpoint, nodes, per_node, slots, smoke,
                              timing_trial=timing_trial, algorithm=algo)

    if check_config:
        result = dict(passed=False, algorithm=algo, requested_desktop_slots=slots)
        try:
            hf_export(model)
            with tempfile.TemporaryDirectory(prefix='cua-verl-config-') as tmp:
                cfg = compose_job(Path(tmp), 'http://127.0.0.1')
            result.update(passed=True, training_batches=cfg.trainer.total_training_steps)
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            if distributed:
                save(Path(distributed) / 'verl-config-check.json', result)
        return

    import ray
    import torch
    from ais_rl_job import local_controller
    from rl_tracking import configure_tracking
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from verl_osworld_trainer import OSWorldGrpoTaskRunner, OSWorldTaskRunner, OSWorldTurnTaskRunner

    if torch.cuda.device_count() != per_node:
        raise RuntimeError(f'Expected {per_node} visible GPU(s) in this AIS process')
    hf_export(model)
    endpoint = os.getenv('CUA_CONTROLLER_URL')
    if not endpoint:
        endpoint = local_controller(Path(os.environ['CUA_LOCAL_DESKTOP_DIR']))
    parent = Path(os.getenv('CUA_CHECKPOINT_DIR', ROOT / 'runs/ais'))
    parent.mkdir(parents=True, exist_ok=True)
    run_dir_env = os.getenv('CUA_VERL_RUN_DIR')
    if run_dir_env:
        directory = Path(run_dir_env).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
    else:
        prefix = f'verl-{algo}-smoke-' if smoke else f'verl-{algo}-'
        directory = Path(tempfile.mkdtemp(prefix=prefix, dir=parent)).resolve()
    directory.chmod(0o755)
    report = directory / 'training.json'
    attempt_report = Path(distributed) / 'training.json' if distributed else report
    result = dict(passed=False, backend='verl', algorithm=algo, stage='configuration', requested_desktop_slots=slots,
                  manifest=str(Path(os.environ['CUA_GRPO_TRAIN_INDICES']).with_name('reviewed.jsonl')))
    if distributed:
        result['distributed_run'] = attempt_report.parent.name

    def record_progress():
        save(attempt_report, result)
        if attempt_report != report:
            save(report, result)

    record_progress()
    if distributed:
        save(Path(distributed) / 'trainer.json', {'report': str(attempt_report), 'config': str(directory / 'config.yaml')})
    print(f'Native verl {algo} | {nodes} x {per_node} GPUs | {slots} desktops | {len(ids)} reviewed tasks | {directory}',
          flush=True)
    try:
        cfg = compose_job(directory, endpoint)
        result.update(stage='startup', training_batches=cfg.trainer.total_training_steps,
                      resume_mode=str(cfg.trainer.resume_mode))
        if algo == 'grpo':
            result.update(old_log_prob_source='rollout_log_probs', loss_agg_mode=cfg.actor_rollout_ref.actor.loss_agg_mode,
                          grpo_episode_equal_weight=_env_flag('CUA_GRPO_EPISODE_WEIGHT', False))
        record_progress()
        runtime = get_ppo_ray_runtime_env()
        runtime['env_vars'].update(
            PYTHONPATH=os.environ['PYTHONPATH'],
            TOKENIZERS_PARALLELISM='false',
            CUA_SAVE_INTERMEDIATE_HF=os.getenv('CUA_SAVE_INTERMEDIATE_HF', '1'),
            CUA_GRPO_EPISODE_WEIGHT='1' if _env_flag('CUA_GRPO_EPISODE_WEIGHT', False) else '0',
        )
        ray.init(address=os.environ.get('CUA_RAY_ADDRESS', 'local'), runtime_env=runtime)
        configure_tracking(ROOT, directory / 'wandb', {})
        os.environ['WANDB_ENTITY'] = 'wangjing07'
        result['stage'] = 'training'
        record_progress()
        if algo == 'turn-ppo':
            runner = OSWorldTurnTaskRunner()
        elif algo == 'grpo':
            runner = OSWorldGrpoTaskRunner()
        else:
            runner = OSWorldTaskRunner()
        runner.run(cfg)
        final = directory / 'checkpoints' / f'global_step_{cfg.trainer.total_training_steps}'
        hf = final_actor(final, nodes * per_node, has_critic=bool(cfg.critic.enable))
        result.update(passed=True, stage='finished', final_checkpoint=str(hf))
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        record_progress()
        ray.shutdown()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-config', action='store_true')
    main(check_config=parser.parse_args().check_config)
