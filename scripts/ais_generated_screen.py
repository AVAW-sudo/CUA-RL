"""Screen a frozen batch of OSWorld generated tasks without changing the RL training split."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time
from zipfile import ZipFile

from ais_frontier import ServiceExited, collector_services, wait_for_shards
from ais_rank_status import read_rank_status
from ais_screen_queue import complete_task, runtime_identity
from ais_vm_check import ROOT, save
from build_generated_screen import CACHE, DESCRIPTOR, NIGHT_DESCRIPTOR, read

RUNS = ROOT / 'runs/ais-generated-screen'


def wait_for_canary(directory):
    deadline = time.monotonic() + int(os.getenv('CUA_FRONTIER_JOIN_SECONDS', '86400'))
    while not read_rank_status(directory / 'canary.json', missing_ok=True, poll=True):
        state = read_rank_status(directory / 'rank-0/status.json', missing_ok=True, poll=True)
        if state and state['status'] == 'failed':
            raise RuntimeError(f"Generated-task canary failed: {state['error']}")
        if time.monotonic() >= deadline:
            raise TimeoutError('Waiting for the generated-task canary')
        time.sleep(3)


def screen(directory, data, desc, rows, rank, lanes, status, world_size=8):
    out = directory / f'rank-{rank}'
    timed = 'sampling_hours' in desc
    queue_id = desc.get('shift_manifest_sha256', desc.get('main_queue_sha256'))
    runtime = runtime_identity()
    runtime['generated_batch_sha256'] = desc['sha256']
    available = {r['task_index'] for r in rows}
    indices = out / 'registered-indices.json'
    save(indices, sorted(available))
    tasks = directory / 'tasks'
    tasks.mkdir(exist_ok=True)
    history = []
    for previous in sorted(RUNS.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1, reverse=True):
        earlier_ais = previous.name.isdigit() and (not directory.name.isdigit() or int(previous.name) < int(directory.name))
        completed_notebook = previous.name.startswith('notebook-') and (previous / 'summary.json').is_file()
        if previous != directory and (earlier_ais or completed_notebook):
            campaign = read_rank_status(previous / 'campaign.json', missing_ok=True)
            if campaign and campaign['runtime'] == runtime:
                history.append(previous)
    if rank == 0:
        save(directory / 'campaign.json', dict(desc, runtime=runtime, ranks=world_size, history=[p.name for p in history]))
    with ExitStack() as stack:
        collector = None

        def collect(destination, *args, **kwargs):
            nonlocal collector
            for attempt in range(2):
                try:
                    if collector is None:
                        collector = stack.enter_context(collector_services(out, indices, available, status, lanes,
                                                                          generated_data=data))
                    return collector(destination, *args, **kwargs)
                except ServiceExited:
                    if attempt:
                        raise
                    stack.close()
                    collector = None

        def run(row, folder=None, wave=1):
            i = row['task_index']
            status.update(status='collecting', current_task=i, sampling_round=wave, scored=0, trials=4)
            save(out / 'status.json', status)
            print(f'Generated screening rank {rank}: {i}', flush=True)
            complete_task(folder or tasks / i, row, history if wave == 1 else [], runtime, collect)
            reviewed = 'main_queue_sha256' in desc or i in desc.get('priority_ids', [])
            if wave == 1 and reviewed and i != rows[0]['task_index']:
                from review_generated_screen import mixed_candidate
                outcome = read(tasks / i / 'outcome.json')
                candidate = mixed_candidate(tasks / i, row, outcome['raw_rewards'])
                if candidate is not None:
                    ready = directory / 'review-ready'
                    ready.mkdir(exist_ok=True)
                    save(ready / (i + '.json'), candidate)
            status['completed'] += 1

        if rank == 0:
            row = rows[0]
            folder = tasks / row['task_index']
            folder.mkdir()
            run(row)
            result = read(folder / 'outcome.json')
            if result['initial_state']['status'] != 'passed' or any(v is None for v in result['raw_rewards']):
                raise RuntimeError(f'Canary needs zero initial reward and four scored trials. See {folder}')
            receipt = dict(task_index=row['task_index'], raw_rewards=result['raw_rewards'], runtime=runtime, queue_sha256=queue_id)
            if timed:
                from generated_night_shift import wait_for_ranks
                if not wait_for_ranks(directory, 'registered-indices.json', world_size, time.time()+3600):
                    raise TimeoutError('Not all eight screening ranks registered within one hour')
                receipt['dispatch_until'] = time.time() + desc['sampling_hours'] * 3600
            save(directory / 'canary.json', receipt)
            print(f'Generated-task canary passed. Opening the queue for {world_size} ranks.', flush=True)
        else:
            wait_for_canary(directory)
        receipt = read_rank_status(directory / 'canary.json')
        if receipt['runtime'] != runtime or receipt.get('queue_sha256') != queue_id:
            raise ValueError('Sampling runtime differs between ranks')
        for row in rows[1:]:
            if timed and time.time() >= receipt['dispatch_until']:
                break
            try:
                (tasks / row['task_index']).mkdir()
            except FileExistsError:
                continue
            run(row)
        if timed:
            from generated_night_shift import repeat_until
            repeat_until(directory, rows[1:], rank, world_size, receipt['dispatch_until'], run)
        status.update(status='shard_complete', current_task=None)
        save(out / 'status.json', status)
    if rank == 0:
        wait_for_shards(directory, world_size)
        finished = {p.parent.name for p in tasks.glob('*/outcome.json')} if timed else available
        results = {i: read_rank_status(tasks / i / 'outcome.json') for i in sorted(finished)}
        controls = Counter(r['initial_state']['status'] for r in results.values())
        scored = sum(sum(v is not None for v in r['raw_rewards']) for r in results.values())
        summary = dict(status='finished', candidate_tasks=len(rows), valid_trials=scored, initial_controls=controls,
                       source_revision=desc['revision'], results=results)
        if timed:
            from generated_night_shift import resample_summary
            summary.update(completed_tasks=len(results), dispatch_until=receipt['dispatch_until'],
                           resample_valid_trials=resample_summary(directory))
        save(directory / 'summary.json', summary)
        print(f'Generated screening finished: {scored} valid trials. {directory / "summary.json"}', flush=True)
        if 'new_tasks' in desc:
            from review_generated_screen import review
            review(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--notebook', action='store_true', help='Run on the current notebook GPU as one local rank')
    queue = parser.add_mutually_exclusive_group()
    queue.add_argument('--night-shift', type=Path, help='Eight-rank discovery and fresh resampling shift manifest')
    queue.add_argument('--main-queue', type=Path, help='Restrict dispatch to independently reviewed operations and CPU controls')
    parser.add_argument('--overnight', action='store_true', help='Use the frozen incremental overnight batch')
    parser.add_argument('--desktops-per-rank', type=int, choices=range(1, 9), default=2)
    args = parser.parse_args()
    if args.night_shift and (args.notebook or not args.overnight or args.desktops_per_rank != 2
                             or int(os.getenv('WORLD_SIZE', '8' if args.plan else '0')) != 8):
        parser.error('Night shift requires an eight-rank AIS job, --overnight and two desktops per rank')
    desc = read(NIGHT_DESCRIPTOR if args.overnight else DESCRIPTOR)
    stage = ExitStack()
    with stage:
        status = None
        world_size = 1 if args.notebook else int(os.getenv('WORLD_SIZE', '1' if args.main_queue else '8'))
        if not args.plan:
            if args.notebook:
                rank = 0
                RUNS.mkdir(parents=True, exist_ok=True)
                prefix = time.strftime('notebook-%Y%m%dT%H%M%SZ-', time.gmtime())
                directory = Path(tempfile.mkdtemp(prefix=prefix, dir=RUNS))
            else:
                job = os.getenv('JOB_ID', '')
                rank = int(os.getenv('RANK', '0' if args.main_queue and world_size==1 else '-1'))
                sizes = range(1, 9) if args.main_queue else (8,)
                if not job.isdigit() or world_size not in sizes or rank not in range(world_size):
                    parser.error('Use an AIS job with one GPU per rank (verified queue: 1 to 8 ranks; full batch: 8)')
                directory = RUNS / job
            out = directory / f'rank-{rank}'
            out.mkdir(parents=True, exist_ok=False)
            status = dict(rank=rank, status='starting' if rank == 0 else 'waiting_for_canary', completed=0)
            save(out / 'status.json', status)
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
            blob = (CACHE / (desc['sha256'] + '.zip')).read_bytes()
            if (hashlib.sha256(blob).hexdigest() != desc['sha256']
                    or desc['revision'] != read(ROOT / 'configs/sources.lock.json')['training_data']['revision']):
                raise ValueError('Generated batch differs from its frozen release')
            with ZipFile(io.BytesIO(blob)) as batch:
                rows = json.loads(batch.read('roster.json'))
                if len({r['task_index'] for r in rows}) != len(rows) or len(rows) != desc['tasks'] or rows[0]['task_index'] != desc['canary']:
                    raise ValueError('Invalid generated-task roster')
                if args.main_queue:
                    from generated_main_gate import select_main_rows
                    rows, selection = select_main_rows(rows, desc, args.main_queue, runtime_identity())
                    desc = dict(desc, **selection)
                if args.night_shift:
                    from generated_night_shift import select_shift_rows
                    rows, selection = select_shift_rows(rows, desc, args.night_shift, runtime_identity())
                    desc = dict(desc, **selection)
                if args.plan:
                    budget = {'first_pass_trial_slots':4*len(rows), 'resample_trials_per_task':4} if args.night_shift else {'max_trials':4*len(rows)}
                    print(json.dumps(dict(desc, ranks=world_size, desktops_per_rank=args.desktops_per_rank, **budget), indent=2))
                    return
                data = Path(stage.enter_context(tempfile.TemporaryDirectory(prefix='cua-generated-')))
                batch.extractall(data)
            os.environ['CUA_SCREEN_PROTOCOL'] = str(ROOT / 'configs/dataset-screen/followup/protocol.json')
            print(f'Generated-task screening rank {rank}: {directory}', flush=True)
            screen(directory, data, desc, rows, rank, args.desktops_per_rank, status, world_size)
        except BaseException as exc:
            if status is not None:
                save(out / 'status.json', dict(status, status='failed', error=repr(exc)))
            raise


if __name__ == '__main__':
    main()
