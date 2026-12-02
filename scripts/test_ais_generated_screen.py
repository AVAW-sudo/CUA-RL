"""Exercise the eight-rank generated-task queue without a GPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ais_generated_screen as campaign
from ais_vm_check import save


class GeneratedScreenTest(unittest.TestCase):
    def exercise(self, canary_scored):
        rows = [dict(task_index=f'generated_{i}') for i in range(16)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / '222'
            calls = []

            @contextmanager
            def services(out, indices, expected, status, lanes, generated_data):
                self.assertEqual(expected, {r['task_index'] for r in rows})
                self.assertEqual(generated_data, root)
                yield lambda folder: calls.append(folder.name)

            def complete(folder, row, history, runtime, collect):
                if row != rows[0]:
                    self.assertTrue((directory / 'canary.json').is_file())
                collect(folder)
                scores = [0, 1, 0, 0] if canary_scored else [None] * 4
                save(folder / 'outcome.json', dict(raw_rewards=scores, initial_state={'status': 'passed'}))

            def run(rank):
                out = directory / f'rank-{rank}'
                out.mkdir(parents=True)
                status = dict(rank=rank, completed=0)
                try:
                    campaign.screen(directory, root, dict(sha256='test', revision='test'), rows, rank, 2, status)
                except BaseException as exc:
                    save(out / 'status.json', dict(status, status='failed', error=repr(exc)))
                    raise

            with (patch.object(campaign, 'RUNS', root), patch.object(campaign, 'runtime_identity', return_value={}),
                  patch.object(campaign, 'collector_services', services), patch.object(campaign, 'complete_task', complete),
                  ThreadPoolExecutor(max_workers=8) as pool):
                futures = [pool.submit(run, rank) for rank in range(8)]
                for future in futures:
                    if canary_scored:
                        future.result(timeout=30)
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'anary'):
                            future.result(timeout=30)
            if canary_scored:
                report = campaign.read(directory / 'summary.json')
                self.assertCountEqual(calls, [r['task_index'] for r in rows])
                self.assertEqual(report['valid_trials'], 64)
            else:
                self.assertEqual(calls, [rows[0]['task_index']])
                self.assertFalse((directory / 'summary.json').exists())

    def test_one_canary_then_shared_queue(self):
        self.exercise(True)

    def test_eight_rank_shift_appends_fresh_groups_until_deadline(self):
        from threading import Event, Lock
        from types import SimpleNamespace
        import time
        import generated_night_shift as shift

        finished = Event()
        lock = Lock()
        now = time.monotonic()
        clock = SimpleNamespace(time=lambda: 100000 if finished.is_set() or time.monotonic()-now > 15 else 1000,
                                monotonic=time.monotonic, sleep=lambda sec: time.sleep(min(sec, 0.01)))
        rows = [dict(task_index=str(n)) for n in range(10)]
        desc = dict(sha256='batch', canary='0', revision='rev', sampling_hours=22, shift_manifest_sha256='shift')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root / '222'
            save_dir = root / '111'
            save_dir.mkdir()
            save(save_dir/'campaign.json', {'runtime':{'generated_batch_sha256':'batch'}})
            repeats = []
            def complete(folder, row, history, runtime, collect):
                repeat = 'resamples' in folder.parts
                self.assertEqual(history, [] if repeat else [save_dir])
                raw = [1, 1, 1, 1] if row['task_index'] in ('0', '1') else [0, 1, 0, 0]
                save(folder/'outcome.json', dict(initial_state={'status':'passed'}, raw_rewards=raw, reused_slots=0))
                if repeat:
                    with lock:
                        repeats.append(row['task_index'])
                        if len(repeats) == 8:
                            finished.set()
            def run(rank):
                (job/f'rank-{rank}').mkdir(parents=True)
                campaign.screen(job, root, desc, rows, rank, 2, {'rank':rank, 'completed':0})
            with patch.multiple(campaign, RUNS=root, runtime_identity=dict, complete_task=complete, time=clock), patch.object(shift,'time',clock):
                with ThreadPoolExecutor(max_workers=8) as pool:
                    list(pool.map(run, range(8)))
            self.assertCountEqual(repeats, [str(n) for n in range(2,10)])
            summary = campaign.read(job/'summary.json')
            self.assertEqual((summary['valid_trials'], summary['resample_valid_trials']), (40, 32))

    def test_unscored_canary_stops_all_ranks(self):
        self.exercise(False)
