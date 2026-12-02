"""Shared, time-bounded follow-up sampling for the eight-rank generated-task queue."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from ais_rank_status import read_rank_status
from ais_vm_check import ROOT, save
from generated_main_gate import select_main_rows


def select_shift_rows(rows, desc, manifest_path, runtime):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if manifest['batch_sha256'] != desc['sha256'] or manifest['sampling_hours'] <= 0:
        raise ValueError('Invalid night shift batch or duration')
    def evidence(name):
        ref = manifest[name]
        path = ROOT / ref['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
            raise ValueError(f'Changed {name} at {path}')
        return path

    priority, gate = select_main_rows(rows, desc, evidence('priority'), runtime)
    reserve = json.loads(evidence('reserve').read_bytes())
    if reserve['batch_sha256'] != desc['sha256']:
        raise ValueError('Discovery pool belongs to another batch')
    ids = [r['task_index'] for r in priority] + reserve['selected_ids']
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate task in the night shift')
    from ais_reviewed_grpo import DEFAULT
    formal = {json.loads(l)['task_index'] for l in DEFAULT.read_bytes().splitlines()}
    catalog = {r['task_index']:r for r in rows}
    selected = [catalog[i] for i in ids if i not in formal or i == desc['canary']]
    return selected, dict(source_tasks=len(rows), tasks=len(selected), new_tasks=len(selected)-1,
                          selected_ids=[r['task_index'] for r in selected], priority_ids=gate['selected_ids'][1:],
                          priority_queue_sha256=gate['main_queue_sha256'], shift_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                          sampling_hours=manifest['sampling_hours'], families=len({r['base_id'] for r in selected}),
                          new_with_skill_hint=sum(bool(r['skill_hint']) for r in selected[1:]),
                          applications=dict(Counter(r['app'] for r in selected)))


def wait_for_ranks(directory, marker, size, deadline):
    pending = set(range(size))
    while pending and time.time() < deadline:
        for rank in tuple(pending):
            out = directory / f'rank-{rank}'
            if (out / marker).is_file():
                pending.remove(rank)
                continue
            state = read_rank_status(out / 'status.json', missing_ok=True, poll=True)
            if state and state['status'] == 'failed':
                raise RuntimeError(f'Rank {rank} failed: {state.get("error")}')
        if pending:
            time.sleep(min(3, max(0, deadline-time.time())))
    return not pending


def repeat_until(directory, rows, rank, size, deadline, run):
    out = directory / f'rank-{rank}'
    wave = 1
    marker = 'first-pass-done.json'
    save(out / marker, {'finished':time.time()})
    if not wait_for_ranks(directory, marker, size, deadline):
        return
    if time.time() >= deadline:
        return
    order = []
    for row in rows:
        result = read_rank_status(directory / 'tasks' / row['task_index'] / 'outcome.json')
        raw = result['raw_rewards']
        if result['initial_state']['status'] == 'passed' and None not in raw and min(raw) < 1:
            order.append((0 if 1 in raw else 1, row))
    order.sort(key=lambda item:item[0])
    while order and time.time() < deadline:
        wave += 1
        folders = directory / 'resamples' / f'round-{wave:03d}' / 'tasks'
        folders.mkdir(parents=True, exist_ok=True)
        for _, row in order:
            if time.time() >= deadline:
                break
            folder = folders / row['task_index']
            try:
                folder.mkdir()
            except FileExistsError:
                continue
            run(row, folder, wave)
        marker = f'resample-{wave:03d}-done.json'
        save(out / marker, {'finished':time.time()})
        if not wait_for_ranks(directory, marker, size, deadline):
            break


def resample_summary(directory):
    results = {}
    for path in sorted((directory / 'resamples').glob('round-*/tasks/*/outcome.json')):
        outcome = read_rank_status(path)
        if outcome['reused_slots'] != 0:
            raise ValueError(f'Resample contained historical scores: {path}')
        results.setdefault(path.parents[2].name, {})[path.parent.name] = outcome['raw_rewards']
    valid = sum(v is not None for wave in results.values() for scores in wave.values() for v in scores)
    save(directory / 'resamples.json', {'valid_trials':valid, 'rounds':results})
    return valid
