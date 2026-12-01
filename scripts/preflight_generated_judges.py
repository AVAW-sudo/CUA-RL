"""CPU preflight for frozen generated Office judges, before allocating rollout GPUs.

A control ZIP contains controls.json and edited Office files. Each task specifies its
task_index and named cases. 'correct' and 'equivalent' require score 1, 'wrong'
requires a score below 1. 'untouched' runs automatically using frozen setup files.
Each case maps absolute guest paths to ZIP members (or null to remove a file).
The report lists the IDs that passed the supplied controls. Exit 1 if any task is held.
"""
import argparse
import hashlib
import json
import logging
import math
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from ais_worker_cache import stage_runtime
from ais_vm_check import ROOT


CACHE = ROOT.parents[1] / 'ENV/cache'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True, help='Frozen generated manifest or campaign.json')
    parser.add_argument('--archive', type=Path, help='Local frozen ZIP when the batch is outside the AIS cache')
    parser.add_argument('--controls', type=Path, required=True, help='ZIP of test artifacts and controls.json')
    parser.add_argument('--output', type=Path, required=True, help='Destination JSON report')
    parser.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    campaign = json.loads(args.batch.read_bytes())
    if args.output.resolve() in {args.batch.resolve(), args.controls.resolve()}:
        parser.error('Report path must be distinct from inputs')
    versions = {}
    for role, name in [('worker', 'ais-osworld-worker'), ('fixtures', 'ais-sft-osworld-inputs')]:
        manifest = CACHE/name/'manifest.json'
        versions[role] = json.loads(manifest.read_bytes())['sha256']
        if 'runtime' in campaign and versions[role] != campaign['runtime'][role]:
            raise ValueError(f'{role} cache differs from the campaign')
    if args.worker is None:
        runtime, _ = stage_runtime(CACHE/'ais-osworld-worker/manifest.json', 'worker')
        fixtures, _ = stage_runtime(CACHE/'ais-sft-osworld-inputs/manifest.json', 'fixtures')
        src = runtime/'SCALE-CUA'
        modules = [src/'scalecua_rl/worker/src', src/'osworld_eval', src/'osworld_env/worker', runtime/'site']
        py = ROOT.parents[1]/'ENV/conda_envs/test-gpu/bin/python'
        os.execve(py, [str(py), '-S', str(Path(__file__).resolve()), *sys.argv[1:], '--worker', str(fixtures/'tasks')],
                  dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=os.pathsep.join(map(str, modules))))
    archive = args.archive or CACHE/'ais-generated-screen'/(campaign['sha256']+'.zip')
    if args.output.resolve() == archive.resolve():
        parser.error('Report path must be distinct from the task archive')
    if hashlib.sha256(archive.read_bytes()).hexdigest() != campaign['sha256']:
        raise ValueError('Frozen task archive checksum mismatch')
    with ZipFile(archive) as batch, ZipFile(args.controls) as controls, TemporaryDirectory() as stage:
        spec = json.loads(controls.read('controls.json'))
        if spec['batch_sha256'] != campaign['sha256']:
            raise ValueError('Controls belong to a different frozen roster')
        tasks = spec['tasks']
        ids = [r['task_index'] for r in tasks]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Empty or duplicate control tasks')
        roster = {r['task_index']: r for r in json.loads(batch.read('roster.json'))}
        from src.task import OSWorldTask
        prefix = 'osworld/judge_functions/generated_tasks/'
        for member in batch.namelist():
            if member.startswith(prefix) and member.endswith('.py'):
                batch.extract(member, stage)
        OSWorldTask._register_judge_functions(SimpleNamespace(logger=logging.getLogger('preflight')), str(Path(stage)/prefix))
        rows = []
        for task in tasks:
            index = task['task_index']
            cfg = json.loads(batch.read(roster[index]['source_path']))
            rows.append(check_task(index, cfg, args.worker/cfg['id'], task['cases'], controls))
    passed = [r['task_index'] for r in rows if r['status']=='passed']
    report = dict(scope='Frozen terminal getter and metric on prepared files; desktop postconfig is not replayed.',
                  batch_sha256=campaign['sha256'], runtime_sha256=versions,
                  control_zip_sha256=hashlib.sha256(args.controls.read_bytes()).hexdigest(),
                  task_count=len(rows), passed_ids=passed, tasks=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=args.output.parent, delete=False) as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        temporary = Path(f.name)
    temporary.replace(args.output)
    print(f'{len(passed)} / {len(rows)} passed the supplied CPU controls; report {args.output}', flush=True)
    return int(len(passed) != len(rows))


def check_task(index, cfg, fixture_dir, cases, controls):
    from desktop_env.evaluators import getters, metrics
    kinds = Counter(case['kind'] for case in cases)
    labels = [case['name'] for case in cases]
    if not kinds['correct'] or not kinds['wrong'] or kinds.keys()-{'correct','wrong','equivalent'}:
        raise ValueError(f'{index}: expected at least one correct and one wrong control')
    if len(set(labels)) != len(labels) or 'untouched' in labels:
        raise ValueError(f'{index}: duplicate or reserved control name')
    sources = {}
    for step in cfg['config']:
        # This offline replay starts with downloaded fixture bytes. Other setup actions
        # may create or edit artifacts and need a separate desktop preflight.
        command = step.get('parameters', {}).get('command')
        mkdir_only = step['type']=='command' and isinstance(command,list) and command[:2]==['mkdir','-p']
        if step['type'] not in {'download','open','sleep'} and not mkdir_only:
            return dict(task_index=index, metric=cfg['evaluator']['func'], status='unsupported_setup',
                        reason=f"Desktop setup requires {step['type']}", cases=[])
        if step['type'] == 'download':
            for f in step['parameters']['files']:
                name = Path(unquote(urlsplit(f['url']).path)).name
                matching = [p for p in fixture_dir.iterdir() if p.name.endswith('_'+name)]
                if len(matching) != 1:
                    raise ValueError(f'{index}: ambiguous or missing fixture {name}')
                sources[f['path']] = matching[0]
    ev = cfg['evaluator']
    rows = []
    for case in [{'name':'untouched','kind':'untouched','files':{}}, *cases]:
        # Load test files before calling the judge; invalid control data is a run error.
        overrides = {k: controls.read(v) if v is not None else None for k, v in case['files'].items()}
        def get_file(path):
            if path in overrides:
                return overrides[path]
            return sources[path].read_bytes() if path in sources else None

        row = dict(name=case['name'],kind=case['kind'])
        try:
            with TemporaryDirectory() as scratch:
                env = SimpleNamespace(cache_dir=scratch, controller=SimpleNamespace(get_file=get_file))
                metric = getattr(metrics, ev['func'])
                try:
                    actual = getattr(getters,'get_'+ev['result']['type'])(env,ev['result'])
                except FileNotFoundError:
                    score = 0.0
                else:
                    args = [actual]
                    if ev.get('expected'):
                        args.append(getattr(getters,'get_'+ev['expected']['type'])(env,ev['expected']))
                    score = float(metric(*args,**ev.get('options',{})))
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f'invalid reward {score}')
            kind = row['kind']
            if kind == 'untouched':
                passed = score == 0
            elif kind == 'wrong':
                passed = score < 1
            else:
                passed = score == 1
            row.update(score=score, passed=passed)
        except Exception as error:
            row.update(score=None, passed=False, error=f'{type(error).__name__}: {error}')
        rows.append(row)
    return dict(task_index=index, metric=ev['func'], status='passed' if all(r['passed'] for r in rows) else 'held',
                cases=rows)


if __name__=='__main__':
    raise SystemExit(main())
