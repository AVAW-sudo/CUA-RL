"""Evaluate one ScaleCUA checkpoint on OSWorld, ScienceBoard and the research dev/test splits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from ais_sft_audit import load_plan
from ais_bench_heldout import heldout_tasks
from ais_sft_runtime import run_campaign
from ais_vm_check import ROOT, save
from checkpoint_specs import checkpoint_spec
from prepare_sft_eval import prepare


def training_report(root, job):
    if not job.isdecimal():
        raise ValueError('--training-job expects a numeric AIS training job ID')
    reports = set()
    for receipt in (root / 'runs/ais-distributed-rl').glob(f'job-{job}-*/trainer.json'):
        # Older runs may point to a shared training.json overwritten by a successful retry.
        result = receipt.with_name('result.json')
        if result.is_file() and not json.loads(result.read_text()).get('passed'):
            continue
        path = Path(json.loads(receipt.read_text())['report'])
        if not path.is_file():
            continue
        report = json.loads(path.read_text())
        if report.get('passed') and report.get('distributed_run', receipt.parent.name) == receipt.parent.name:
            reports.add(path)
    if len(reports) != 1:
        raise ValueError(f'Expected one successful training report for job {job}, found {len(reports)}. '
                         'For a specific saved step, use --checkpoint with its Hugging Face export directory.')
    return str(reports.pop())


def hf_export(value):
    path = Path(value).expanduser().resolve(strict=True)
    if (path / 'training.json').is_file():
        path = path / 'training.json'
    if path.is_file():
        if path.name != 'training.json':
            raise ValueError('Expected a Hugging Face export directory or training.json')
        report = json.loads(path.read_text())
        if not report.get('passed') or not report.get('final_checkpoint'):
            raise ValueError(f'No successful final checkpoint in {path}')
        path = (path.parent / report['final_checkpoint']).resolve(strict=True)
    if (path / 'huggingface').is_dir():
        path = path / 'huggingface'
    for name in ('config.json', 'tokenizer_config.json', 'preprocessor_config.json'):
        if not (path / name).is_file():
            raise ValueError(f'Missing {name} in {path}')
    index = path / 'model.safetensors.index.json'
    names = sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.is_file() else ['model.safetensors']
    if not names or any(Path(n).name != n or not (path / n).is_file() or not (path / n).stat().st_size for n in names):
        raise ValueError(f'Incomplete Hugging Face weights in {path}')
    return path, names


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def local_model_spec(directory, model, names):
    # Hash the shared export once for this job. Each node verifies its own staged copy.
    path = directory / 'model.json'
    with (directory / 'model.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if not path.exists():
            weights = {n: file_digest(model / n) for n in names}
            metadata = {p.name: file_digest(p) for p in model.iterdir()
                        if p.is_file() and p.suffix in ('.json', '.model', '.jinja', '.txt')}
            revision = hashlib.sha256(json.dumps([weights, metadata], sort_keys=True).encode()).hexdigest()
            save(path, {'model_id': 'local/' + model.parent.name + '/' + model.name, 'model_dir': str(model),
                        'model_revision': revision, 'served_model_name': 'scalecua-bench-' + revision[:12],
                        'weight_record': {'revision': revision, 'sha256': weights, 'metadata_sha256': metadata}})
        spec = json.loads(path.read_text())
        if spec['model_dir'] != str(model):
            raise ValueError(f'Ranks selected different checkpoints for {directory}')
    return spec


def assignments(groups, checkpoint, scienceboard_setup='released'):
    benchmarks = list(groups)
    width = 8 // len(benchmarks)
    result = []
    for rank in range(8):
        name = benchmarks[rank // width]
        profiles = ['released']
        if name == 'scienceboard':
            profiles = ['released', 'restored'] if scienceboard_setup == 'both' else [scienceboard_setup]
        result.append({'benchmark': name, 'checkpoint': checkpoint, 'profiles': profiles,
                       'tasks': groups[name][rank % width::width]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['all', 'official', 'heldout', 'osworld', 'scienceboard', 'dev', 'test'], default='all')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--checkpoint',
                           help='osworld-sft, scienceboard-sft, an HF export directory, or the training run directory')
    selection.add_argument('--training-job', metavar='ID', help='Evaluate the final checkpoint of a completed distributed AIS RL job')
    parser.add_argument('--suite', choices=['full', 'pilot'], default='full',
                        help='Use the full or fixed 30/20 official benchmark lists; dev/test always use their full splits')
    parser.add_argument('--scienceboard-setup', choices=['released', 'restored', 'both'], default='released',
                        help='Select ScienceBoard initial states. Each setup gets its own scores.')
    parser.add_argument('--plan', action='store_true', help='Display task counts on CPU without starting an AIS job')
    args = parser.parse_args()
    if not (args.plan or args.checkpoint or args.training_job):
        parser.error('Select the model to evaluate with --checkpoint or --training-job')
    try:
        checkpoint = training_report(ROOT, args.training_job) if args.training_job else args.checkpoint or 'osworld-sft'
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    job = os.getenv('JOB_ID', '')
    if not args.plan and (not job.isdecimal() or os.getenv('WORLD_SIZE') != '8' or
                          os.getenv('RANK') not in {str(i) for i in range(8)}):
        parser.error('bench requires eight single-GPU AIS ranks')
    source = prepare()
    official, protocol = load_plan(source, full=True)
    groups = {}
    for name, tasks in official.items():
        if args.benchmark in ('all', 'official', name):
            subset = tasks if args.suite == 'full' else json.loads((ROOT / f'configs/original-pilot/{name}-eval.json').read_text())
            if not subset or len(set(subset)) != len(subset) or set(subset) - set(tasks):
                raise ValueError(f'Invalid benchmark subset: {name}')
            groups[name] = subset
    for split in ('dev', 'test'):
        if args.benchmark in ('all', 'heldout', split):
            groups[split] = heldout_tasks(split)
    requested_checkpoint = checkpoint
    directory = ROOT / 'runs/ais-benchmarks' / job
    if not args.plan:
        directory.mkdir(parents=True, exist_ok=True)
    if checkpoint in ('osworld-sft', 'scienceboard-sft'):
        spec = checkpoint_spec(ROOT, checkpoint)
        identity = spec['model_revision']
    else:
        try:
            model, names = hf_export(checkpoint)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        identity = str(model)
        checkpoint = 'reproduced-rl'
        if not args.plan:
            spec = local_model_spec(directory, model, names)
            os.environ['CUA_BENCH_MODEL_SPEC'] = str(directory / 'model.json')
            identity = spec['model_revision']
    shards = assignments(groups, checkpoint, args.scienceboard_setup)
    counts = {k: len(v) for k, v in groups.items()}
    plan = {'checkpoint': requested_checkpoint, 'training_job': args.training_job, 'identity': identity, 'suite': args.suite, 'tasks': counts,
            'per_rank': [[s['benchmark'], len(s['tasks'])] for s in shards],
            'profiles': {s['benchmark']: s['profiles'] for s in shards}}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.plan:
        return
    rank = int(os.environ['RANK'])
    os.environ['CUA_BENCH_PROTOCOL'] = 'scienceboard' if shards[rank]['benchmark'] == 'scienceboard' else 'osworld'
    digest = hashlib.sha256(json.dumps([groups, plan, protocol], sort_keys=True).encode())
    if 'dev' in groups or 'test' in groups:
        for name in ('ais_bench_heldout.py', 'ais_desktop_service.py', 'ais_frontier.py', 'collect_frontier_rates.py'):
            digest.update((ROOT / 'scripts' / name).read_bytes())
    for name in sorted({'scienceboard' if k == 'scienceboard' else 'osworld' for k in groups}):
        settings = checkpoint_spec(ROOT, name + '-sft')['state_file']
        digest.update((ROOT / 'runs' / settings).read_bytes())
    path = directory / 'plan.json'
    record = dict(plan, plan_sha256=digest.hexdigest())
    with (directory / 'plan.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError(f'This job already has a different benchmark plan: {path}')
        else:
            save(path, record)
    run_campaign(directory, rank, source, groups, digest.hexdigest(), full=True, shards=shards)


if __name__ == '__main__':
    main()
