import json
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import unittest

from ais_reviewed_grpo import DEFAULT, ROOT, freeze_inputs, reviewed_rates
from ais_reviewed_tasks import training_catalogue


class ReviewedGrpoTests(unittest.TestCase):
    def test_frozen_rates_and_worker_indices_match(self):
        source = DEFAULT.read_bytes()
        groups, approved = training_catalogue()
        allowed = {i for group in groups.values() for i in group}
        rates, roles = reviewed_rates(source, allowed, approved)
        self.assertEqual({i: rates[i] for i in approved['tasks']}, {i: 0.5 for i in approved['tasks']})
        legacy = DEFAULT.with_name('grpo-reviewed-23623393.jsonl').read_bytes()
        previous, _ = reviewed_rates(legacy, allowed, approved)
        self.assertEqual(set(rates) - set(previous), set(approved['tasks']))
        self.assertEqual(dict(roles), {'main': 67, 'component': 64, 'breadth': 64})
        with tempfile.TemporaryDirectory() as tmp:
            with ThreadPoolExecutor(max_workers=8) as pool:
                paths = list(pool.map(lambda _: freeze_inputs(Path(tmp), source, 'osworld-pilot', rates), range(8)))
            self.assertEqual(len(set(paths)), 1)
            inputs = paths[0]
            indices = inputs / 'train-indices.json'
            self.assertEqual(json.loads(indices.read_text()), list(rates))
            self.assertEqual(json.loads((inputs / 'initial_pass_rates.json').read_text()), {'osworld-pilot': rates})
            self.assertEqual((inputs / 'reviewed.jsonl').read_bytes(), source)
            # Echo the real desktop entry arguments without starting a VM.
            worker = subprocess.check_output(
                ['bash', str(ROOT / 'AIS_ENTRY.txt'), 'rl-desktop', '--concurrency', '2'],
                env=dict(os.environ, CUA_GRPO_TRAIN_INDICES=str(indices), CUA_WORKER_PYTHON='/bin/echo'),
                text=True)
            self.assertIn(f'--rl-worker --task-indices {indices} --concurrency 2', worker)

    def test_generated_rows_require_approved_id_and_frozen_batch(self):
        groups, approved = training_catalogue()
        allowed = {i for indices in groups.values() for i in indices}
        row = next(r for r in map(json.loads, DEFAULT.read_bytes().splitlines())
                   if r['task_index'] in approved['tasks'])
        for batch in (None, 'wrong-release'):
            with self.subTest(batch=batch), self.assertRaisesRegex(ValueError, 'generated batch'):
                reviewed_rates(json.dumps(dict(row, generated_batch_sha256=batch)), allowed, approved)
        held = row['task_index'].rsplit('_', 1)[0] + '_62'
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            reviewed_rates(json.dumps(dict(row, task_index=held)), allowed, approved)

    def test_rejects_ineligible_duplicate_and_unscored_rows(self):
        row = json.loads(DEFAULT.read_bytes().splitlines()[0])
        allowed = {row['task_index']}
        for changes in ({'training_eligible': False}, {'valid_trials': 3}, {'frontier_rate': -1},
                        {'task_index': 'unknown'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                reviewed_rates(json.dumps(dict(row, **changes)), allowed)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            reviewed_rates('\n'.join([json.dumps(row)] * 2), allowed)


if __name__ == '__main__':
    unittest.main()
