"""Launch GRPO, token PPO or Turn-PPO on the same reviewed OSWorld training manifest."""
import argparse
from collections import Counter
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'configs/dataset-screen/reviewed-20261201.jsonl'
MAINLINE_REVIEWED = DEFAULT.with_name('reviewed-128-20261202.jsonl')


def reviewed_rates(source, training_ids, generated=None):
    rates = {}
    roles = Counter()
    for line in source.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = row['task_index']
        role = row.get('selection_role')
        if task_id not in training_ids or task_id in rates:
            raise ValueError(f'Unknown or duplicate OSWorld training ID: {task_id}')
        if generated is not None:
            batch = generated['batch_sha256'] if task_id in generated['tasks'] else None
            if row.get('generated_batch_sha256') != batch:
                raise ValueError(f'Unexpected generated batch for {task_id}')
        reviewed = row.get('training_eligible', row.get('judge_controls_reviewed'))
        if (reviewed is not True or row.get('judge_controls_reviewed', True) is not True
                or role not in ('main', 'component', 'breadth')):
            raise ValueError(f'Task has not passed training review: {task_id}')
        wins = row.get('full_credit_trials')
        if row.get('valid_trials') != 4 or type(wins) is not int or not 0 <= wins <= 4:
            raise ValueError(f'Expected four scored Frontier trials: {task_id}')
        rate = wins / 4
        if row.get('frontier_rate', rate) != rate:
            raise ValueError(f'Inconsistent Frontier score: {task_id}')
        rates[task_id] = rate
        roles[role] += 1
    if not rates:
        raise ValueError('Empty reviewed task list')
    return rates, roles


def freeze_inputs(parent, source, task_name, rates):
    # Every rank may arrive at once. Publish the entire immutable directory at once.
    digest = hashlib.sha256(source).hexdigest()
    destination = parent / digest
    parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_dir():
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            staging = Path(tmp) / 'inputs'
            staging.mkdir(mode=0o755)
            (staging / 'reviewed.jsonl').write_bytes(source)
            (staging / 'train-indices.json').write_text(json.dumps(list(rates)) + '\n')
            (staging / 'initial_pass_rates.json').write_text(json.dumps({task_name: rates}) + '\n')
            try:
                staging.rename(destination)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    return destination


def training_config(root, pilot, algorithm, task_count=None, smoke=False):
    import yaml
    config = yaml.safe_load((root / pilot['training_config']).read_text())
    if algorithm == 'ppo':
        overrides = yaml.safe_load((root / 'configs/qwen3vl-osworld-ppo-8gpu.yaml').read_text())
        for key, value in overrides.items():
            if isinstance(value, dict) and key in config:
                config[key].update(value)
            else:
                config[key] = value
        if smoke:
            config.update(max_steps=2, save_interval=1)
            config['train'].update(batch_size=4, n=4)
        if task_count is not None:
            config['train']['batch_size'] = min(config['train']['batch_size'], task_count)
    elif algorithm != 'grpo':
        raise ValueError(f'Unknown training algorithm {algorithm}')
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=('ppo', 'grpo', 'turn-ppo'), default='grpo')
    parser.add_argument('--backend', choices=('verl', 'agentrl'),
                        help='PPO and Turn-PPO default to verl; GRPO supports agentrl (default) and verl.')
    parser.add_argument('--reviewed', type=Path, help='Override the reviewed OSWorld training JSONL for this recipe')
    parser.add_argument('--run-dir', type=Path,
                        help='Reuse a fixed verl run directory and auto-resume from its latest checkpoint')
    parser.add_argument('--plan', action='store_true', help='Validate the dataset and show the budget on CPU')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--smoke', action='store_true', help='One real eight-GPU batch of 4 prompts x 4 rollouts')
    budget.add_argument('--timing-trial', action='store_true', help='Native verl: train for three full-sized batches and save')
    args = parser.parse_args()
    is_ppo = args.algorithm in ('ppo', 'turn-ppo')
    turn_ppo = args.algorithm == 'turn-ppo'
    backend = args.backend or ('verl' if is_ppo else 'agentrl')
    if args.reviewed is None:
        args.reviewed = MAINLINE_REVIEWED if backend == 'verl' and args.algorithm in ('grpo', 'turn-ppo') else DEFAULT
    if turn_ppo and backend != 'verl':
        parser.error('Turn-PPO requires the verl backend')
    if args.smoke and not (is_ppo or backend == 'verl'):
        parser.error('--smoke is available for ppo, turn-ppo, or verl grpo')
    if args.timing_trial and backend != 'verl':
        parser.error('--timing-trial requires the verl backend')
    if args.run_dir is not None and backend != 'verl':
        parser.error('--run-dir requires the verl backend')
    if args.run_dir is not None:
        os.environ['CUA_VERL_RUN_DIR'] = str(args.run_dir.expanduser().resolve())
    ranks = int(os.getenv('WORLD_SIZE', '8' if args.plan else '1'))
    if ranks not in (1, 8):
        parser.error('AIS RL jobs require eight single-GPU ranks or one eight-GPU host')
    # Offload Rank 0 (Ray head + driver + controller) by default on 8-rank AIS jobs so
    # 16 or 24 desktops do not push the driver node into Ray's host-RAM OOM killer.
    if ranks == 8:
        if not os.getenv('CUA_RL_TOTAL_DESKTOPS') and not os.getenv('CUA_RL_DESKTOPS_PER_RANK'):
            os.environ['CUA_RL_TOTAL_DESKTOPS'] = '16'
        if os.getenv('CUA_RL_TOTAL_DESKTOPS') and os.getenv('CUA_RL_RANK0_DESKTOPS') is None:
            os.environ['CUA_RL_RANK0_DESKTOPS'] = '0'
    elif not os.getenv('CUA_RL_TOTAL_DESKTOPS') and not os.getenv('CUA_RL_DESKTOPS_PER_RANK'):
        os.environ['CUA_RL_TOTAL_DESKTOPS'] = '16'
    if turn_ppo or (args.algorithm == 'grpo' and backend == 'verl'):
        os.environ.setdefault('WANDB_MODE', 'online')
    if args.algorithm == 'grpo' and backend == 'agentrl':
        # Fix upstream segment-count bias in AgentRL GRPO unless explicitly disabled.
        os.environ.setdefault('CUA_GRPO_EPISODE_NORM', '1')
    pilot = json.loads((ROOT / 'configs/original-rl-pilot-pipeline.json').read_text())
    from ais_reviewed_tasks import training_catalogue
    groups, generated = training_catalogue()
    try:
        source = args.reviewed.read_bytes()
        rates, roles = reviewed_rates(source, {i for group in groups.values() for i in group}, generated)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f'{args.reviewed}: {exc}')
    print(f'{args.algorithm.upper()} | {len(rates)} reviewed OSWorld tasks | {dict(roles)} | {args.reviewed}', flush=True)
    if args.plan:
        if backend == 'verl':
            from ais_verl_ppo import plan
            print(json.dumps(dict(plan(len(rates), args.smoke, timing_trial=args.timing_trial,
                                       algorithm=args.algorithm),
                                  dataset_sha256=hashlib.sha256(source).hexdigest()), indent=2))
            return
        config = training_config(ROOT, pilot, args.algorithm, len(rates), args.smoke)
        print(json.dumps({'model': Path(config['model_path']).name, 'advantage': config['advantage']['adv_estimator'],
                          'episode_adv_norm': os.getenv('CUA_GRPO_EPISODE_NORM') == '1',
                          'frontier': config['dynamic_sampling']['enabled'], 'prompts_per_step': config['train']['batch_size'],
                          'rollouts_per_prompt': config['train']['n'], 'update_opportunities': config['max_steps'] - 1,
                          'initial_full_credit_rates': dict(sorted(Counter(rates.values()).items())),
                          **({'critic': config['critic'], 'gae': config['advantage'], 'actor_epochs': config['actor_epochs']}
                             if args.algorithm == 'ppo' else {}),
                          'dataset_sha256': hashlib.sha256(source).hexdigest()}, indent=2))
        return
    if backend == 'verl':
        from ais_verl_ppo import OVERLAY, VERL_SOURCE, recipe
        recipe(len(rates), args.smoke, timing_trial=args.timing_trial, algorithm=args.algorithm)
        if not (VERL_SOURCE / 'verl/__init__.py').is_file():
            parser.error('Initialize the verl source with git submodule update --init third_party/verl')
        if not (OVERLAY / 'tensordict/__init__.py').is_file():
            parser.error(f'Missing {OVERLAY}. Install configs/verl-ppo-080-requirements.txt as described in AIS_USAGE.md.')
    inputs = freeze_inputs(ROOT / 'runs/ais-grpo-inputs', source, pilot['task_name'], rates)
    os.environ.update(CUA_RL_ALGORITHM=args.algorithm, CUA_RL_BACKEND=backend, CUA_PPO_SMOKE=str(int(args.smoke)),
                      CUA_PPO_TIMING_TRIAL=str(int(args.timing_trial)),
                      CUA_GRPO_TRAIN_INDICES=str(inputs / 'train-indices.json'),
                      CUA_FRONTIER_RATES=str(inputs / 'initial_pass_rates.json'))
    os.execlp('bash', 'bash', str(ROOT / 'AIS_ENTRY.txt'), 'rl')


if __name__ == '__main__':
    main()
