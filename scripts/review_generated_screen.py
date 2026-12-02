"""Check generated-screen receipts and publish the mixed-score candidates for main-task review."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import json
import os
from zipfile import ZipFile

from ais_dataset_screen import coverage, expected_protocol
from ais_frontier_shards import require_equivalent_protocol
from ais_rank_status import read_rank_status
from ais_vm_check import ROOT, save
from build_generated_screen import CACHE, read


def mixed_candidate(folder, row, raw):
    i = row['task_index']
    candidate = None
    if None not in raw and 0 < raw.count(1) < 4:
        traces = []
        for number in (raw.index(1) + 1, next(n for n, score in enumerate(raw, 1) if score < 1)):
            slot = folder / 'episodes' / i / str(number)
            attempt = read(slot / 'result.json')['attempt']
            traces.append(str((slot / f'trace-{attempt:02d}.jsonl').relative_to(ROOT)))
        candidate = dict(task_index=i, base_id=row['base_id'], prompt=row['prompt'],
                         skill_hint=row['skill_hint'], raw_rewards=raw, success_trace=traces[0],
                         below_full_credit_trace=traces[1])
    return candidate


def review(directory):
    desc = read(directory / 'campaign.json')
    blob = (CACHE / (desc['sha256'] + '.zip')).read_bytes()
    if hashlib.sha256(blob).hexdigest() != desc['sha256']:
        raise ValueError('Archived generated batch hash mismatch')
    with ZipFile(io.BytesIO(blob)) as batch:
        roster = {r['task_index']: r for r in json.loads(batch.read('roster.json'))}
    if len(roster) != desc.get('source_tasks', desc['tasks']):
        raise ValueError('Archived roster count mismatch')
    if 'selected_ids' in desc:
        roster = {i: roster[i] for i in desc['selected_ids']}
        if len(roster) != desc['tasks']:
            raise ValueError('Selected roster count mismatch')
    os.environ['CUA_SCREEN_PROTOCOL'] = str(ROOT / 'configs/dataset-screen/followup/protocol.json')

    def check(path):
        folder = path.parent
        i = folder.name
        outcome = read(path)
        if outcome['task_index'] != i or outcome['candidate'] != roster[i]:
            raise ValueError(f'Candidate differs from frozen roster at {path}')
        protocol = read(folder / 'episodes/protocol.json')
        require_equivalent_protocol(protocol, expected_protocol(folder / 'indices.json'))
        verified = coverage(folder, [i], protocol, overnight=True)[i]
        raw = verified['raw_rewards']
        if raw != outcome['raw_rewards'] or verified['initial_state'] != outcome['initial_state']:
            raise ValueError(f'Receipts differ from {path}')
        candidate = mixed_candidate(folder, roster[i], raw)
        return verified['initial_state']['status'], raw.count(None), candidate

    # A manual snapshot may overlap final publication by rank 0.
    with (directory / 'cpu-review.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = sorted((directory / 'tasks').glob('*/outcome.json'))
        controls, candidates, valid = Counter(), [], 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for state, missing, candidate in pool.map(check, paths):
                controls[state] += 1
                valid += 4 - missing
                if candidate:
                    candidates.append(candidate)
        report = dict(job=directory.name, verified_tasks=len(paths), roster_tasks=len(roster),
                      valid_trials=valid, initial_controls=controls, mixed_score_tasks=len(candidates))
        print(json.dumps(report, ensure_ascii=False), flush=True)
        save(directory / 'cpu-review.json', dict(report, candidates=candidates))
        print(directory / 'cpu-review.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', nargs='?', help='AIS job ID or notebook run name (default: newest AIS job)')
    parser.add_argument('--status', action='store_true', help='Show progress without checking trial contents')
    args = parser.parse_args()
    runs = ROOT / 'runs/ais-generated-screen'
    job = args.job
    if job is None and runs.is_dir():
        job = max((p.name for p in runs.iterdir() if p.is_dir() and p.name.isdecimal()), key=int, default=None)
    if not job or '/' in job or not (job.isdecimal() or job.startswith('notebook-')) or not (runs / job).is_dir():
        parser.error(f'No generated-screen job for {job!r}')
    directory = runs / job
    if args.status:
        desc = read_rank_status(directory / 'campaign.json', missing_ok=True, poll=True) or {}
        finished = sum(1 for _ in (directory / 'tasks').glob('*/outcome.json'))
        print(f"Job {job} | outcomes {finished}/{desc.get('tasks', '?')}")
        if 'sampling_hours' in desc:
            from datetime import datetime, timedelta, timezone
            receipt = read_rank_status(directory / 'canary.json', missing_ok=True, poll=True) or {}
            if 'dispatch_until' in receipt:
                end = datetime.fromtimestamp(receipt['dispatch_until'], timezone(timedelta(hours=8)))
                repeats = sum(1 for _ in (directory / 'resamples').glob('round-*/tasks/*/outcome.json'))
                print(f'Fresh resample groups completed: {repeats} | dispatch until {end.isoformat(timespec="minutes")}')
        for rank in range(desc.get('ranks', 8)):
            state = read_rank_status(directory / f'rank-{rank}/status.json', missing_ok=True, poll=True) or {}
            print(rank, state.get('status', 'awaiting status'), state.get('completed', 0),
                  state.get('error') or state.get('current_task') or '')
    else:
        review(directory)


if __name__ == '__main__':
    main()
