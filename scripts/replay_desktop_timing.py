"""Replay observed desktop durations with fixed tasks, policy data and terminal scores."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from heapq import heapreplace
import json
import math
from pathlib import Path
import random
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGNS = ('ais-frontier-campaigns', 'ais-dataset-screen', 'ais-screen-expand',
             'ais-screen-followup', 'ais-generated-screen')


@dataclass(frozen=True)
class Trial:
    run: int
    reset: float
    inference: float
    interact: float
    calls: int
    last_interact: float | None
    prefix_seconds: dict[int, float]

    @property
    def total(self):
        return self.reset + self.inference + self.interact


def measured_trials(manifest):
    roles = {row['task_index']: row['selection_role'] for row in map(json.loads, manifest.read_text().splitlines())}
    slots = defaultdict(dict)
    jobs = sorted((p for group in CAMPAIGNS for p in (ROOT / 'runs' / group).glob('[0-9]*')
                   if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    for job in jobs:
        directories = (job.glob('rank-*/episodes/*') if job.parent.name in CAMPAIGNS[:2]
                       else job.glob('tasks/*/episodes/*'))
        for directory in directories:
            if directory.name not in roles:
                continue
            for receipt in directory.glob('*/result.json'):
                result = json.loads(receipt.read_text())
                attempt = result.get('attempt')
                reward = result.get('raw_reward')
                if type(attempt) is not int or type(reward) not in (float, int) or not 0 <= reward <= 1:
                    continue
                path = receipt.with_name(f'attempt-{attempt:02d}.json')
                if not path.is_file():
                    continue
                record = json.loads(path.read_text())
                timing = record.get('timings', {})
                seconds = [timing.get(f'{key}_seconds') for key in ('initialization', 'inference', 'environment')]
                if not all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in seconds):
                    continue
                turns = record.get('turn_timings', [])
                calls = record['model_calls']
                # A local context-limit exit can occur before the last controller call.
                last = turns[-1]['environment_seconds'] if turns and len(turns) == calls else None
                prefixes = {depth: sum(t['inference_seconds'] + t['environment_seconds'] for t in turns[:depth])
                            for depth in (5, 10, 20) if len(turns) > depth}
                run = result['run_number']
                slots[directory.name][run] = Trial(run, *seconds, calls, last, prefixes)
    return {task: [runs[n] for n in sorted(runs)] for task, runs in sorted(slots.items())}, roles


def queue_seconds(durations, desks):
    available = [0.] * desks
    for seconds in durations:
        heapreplace(available, available[0] + seconds)
    return max(available)


def worker_minutes(durations, desks, *, contiguous=False):
    # Formal experiment: 16 prompts x 8 attempts, 8 workers.
    if contiguous:
        chunks = [durations[i:i + 16] for i in range(0, len(durations), 16)]
    else:
        chunks = [durations[i::8] for i in range(8)]
    return max(queue_seconds(chunk, desks) for chunk in chunks) / 60


def distribution(values):
    return dict(mean=round(mean(values), 2), median=round(median(values), 2),
                p90=round(sorted(values)[math.ceil(.9 * len(values)) - 1], 2))


def replay(trials, batches, seed):
    rng = random.Random(seed)
    tasks = list(trials)
    output = defaultdict(list)
    for _ in range(batches):
        selected = rng.sample(tasks, 16)
        batch = [rng.choice(trials[k]) for k in selected for _ in range(8)]
        times = [v.total for v in batch]
        output['contiguous16'].append(worker_minutes(times, 2, contiguous=True))
        output['striped16'].append(worker_minutes(times, 2))
        output['striped24_no_contention'].append(worker_minutes(times, 3))
        output['global_fifo16'].append(queue_seconds(times, 16) / 60)
        for name, stage, reduction in [('halve_reset', 'reset', .5), ('reduce_inference_20pct', 'inference', .2),
                                       ('reduce_interact_20pct', 'interact', .2)]:
            reduced = [v.total - reduction * getattr(v, stage) for v in batch]
            output[name].append(worker_minutes(reduced, 2))
    return {k: distribution(v) for k, v in output.items()}


def replay_long_tasks_first(trials, batches, seed):
    # Train the duration estimate on odd slots and score on even slots, then swap.
    # Never use the evaluated rollout's own duration to assign its place in the queue.
    rng = random.Random(seed)
    fifo, longest_first = [], []
    for fold in (0, 1):
        observed, heldout = {}, {}
        for k, rows in trials.items():
            past = [v.total for v in rows if v.run % 2 != fold]
            future = [v.total for v in rows if v.run % 2 == fold]
            if past and future:
                observed[k], heldout[k] = mean(past), future
        if len(heldout) < 16:
            continue
        for _ in range(batches):
            selected = rng.sample(list(heldout), 16)
            batch = [(k, rng.choice(heldout[k])) for k in selected for _ in range(8)]
            fifo.append(worker_minutes([t for _, t in batch], 2))
            lanes = [sorted(batch[i::8], key=lambda row: observed[row[0]], reverse=True) for i in range(8)]
            longest_first.append(max(queue_seconds([t for _, t in lane], 2) for lane in lanes) / 60)
    if not fifo:
        return {'batches': 0}
    return {'batches': len(fifo), 'striped_fifo': distribution(fifo), 'striped_longest_first': distribution(longest_first)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'configs/dataset-screen/reviewed-20261201.jsonl')
    parser.add_argument('--batches', type=int, default=400)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    trials, roles = measured_trials(args.manifest)
    if len(trials) < 16 or args.batches <= 0:
        parser.error('Requires at least 16 measured tasks and a positive batch count')
    rows = [v for task in trials.values() for v in task]
    stages = {key: round(mean(mean(getattr(v, key) for v in task) for task in trials.values()), 2)
              for key in ('reset', 'inference', 'interact', 'total', 'calls')}
    last = [v.last_interact for v in rows if v.last_interact is not None]
    by_role = {role: distribution([mean(v.total for v in task) for k, task in trials.items() if roles[k] == role])
               for role in sorted({roles[k] for k in trials})}
    prefixes = {}
    for depth in (5, 10, 20):
        elapsed = [v.prefix_seconds[depth] for v in rows if depth in v.prefix_seconds]
        prefixes[depth] = dict(trials=len(elapsed), interaction_seconds=distribution(elapsed) if elapsed else None)
    print(json.dumps(dict(tasks=len(trials), manifest_tasks=len(roles), trials=len(rows),
                          task_weighted_seconds=stages, role_task_seconds=by_role,
                          final_interact_seconds=distribution(last) if last else None, final_interact_trials=len(last),
                          prefixes_before_next_turn=prefixes,
                          batch_minutes=replay(trials, args.batches, args.seed),
                          heldout_order_minutes=replay_long_tasks_first(trials, args.batches, args.seed)), indent=2))


if __name__ == '__main__':
    main()
