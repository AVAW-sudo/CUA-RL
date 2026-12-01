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

    def test_unscored_canary_stops_all_ranks(self):
        self.exercise(False)
