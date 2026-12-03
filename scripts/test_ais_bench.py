"""Check that evaluation preserves checkpoint identity, split membership and score coverage."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ais_bench import assignments, hf_export, local_model_spec, training_report
from ais_bench_heldout import heldout_tasks, save_heldout_scores
from ais_sft_audit import publish_summary
from ais_vm_check import save
from rl_tracking import configure_tracking
from sft_local_weights import prepare_weights


class BenchTest(unittest.TestCase):
    def test_heldout_retains_an_unscored_attempt_and_checks_the_model(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            shard = {'checkpoint': 'reproduced-rl', 'tasks': ['os/item']}
            slot = out / 'episodes/os_item/1'
            slot.mkdir(parents=True)
            save(slot / 'attempt-01.json', {'error': 'desktop timed out'})
            model = {'model_revision': 'revision', 'served_model_name': 'same-checkpoint'}
            path = out / 'episodes/protocol.json'
            save(path, dict(model_revision='revision', services=[model], runs_per_task=1))
            with patch('ais_bench_heldout.checkpoint_spec', return_value=model):
                save_heldout_scores(out, shard, ['os_item'], path)
                summary = json.loads((out / 'summary.json').read_text())
                self.assertEqual(summary['scored'], 0)
                self.assertIsNone(summary['tasks'][0]['score'])
                self.assertEqual(summary['tasks'][0]['errors'], ['desktop timed out'])
                save(path, dict(model_revision='another-revision', services=[model], runs_per_task=1))
                with self.assertRaisesRegex(ValueError, 'checkpoint'):
                    save_heldout_scores(out, shard, ['os_item'], path)

    def test_heldout_coverage(self):
        groups = {name: heldout_tasks(name) for name in ('dev', 'test')}
        self.assertEqual([len(groups[k]) for k in ('dev', 'test')], [181, 177])
        shards = assignments(groups, 'reproduced-rl')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank, shard in enumerate(shards):
                out = root / f'rank-{rank}'
                out.mkdir()
                rows = []
                for task in shard['tasks']:
                    domain, identifier = task.split('/')
                    score = 0 if shard['benchmark'] == 'dev' else 0.5
                    rows.append(dict(domain=domain, id=identifier, score=score, status='completed'))
                if rank == 0:
                    rows[0].update(score=None, status='infrastructure_error')
                save(out / 'status.json', dict(status='finished_with_unscored' if rank == 0 else 'finished',
                                               plan_sha256='p', assignment=shard, results={'released': rows}))
            self.assertTrue(publish_summary(root, groups, 'p', shards))
            report = json.loads((root / 'summary.json').read_text())['groups']
            dev, test = report['dev-released'], report['test-released']
            self.assertEqual((dev['scored'], dev['mean_score'], dev['mean_on_scored']), (180, None, 0))
            self.assertEqual((test['scored'], test['mean_score'], test['full_credit']), (177, 0.5, 0))
            self.assertEqual(set(test['tasks']), set(groups['test']))
            self.assertEqual(set(dev['tasks']), set(groups['dev']))

    def test_training_job_resolves_exact_export_and_stages_verified_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / 'global_step_25'
            hf = ckpt / 'huggingface'
            hf.mkdir(parents=True)
            for name in ('config.json', 'preprocessor_config.json', 'tokenizer_config.json'):
                save(hf / name, {})
            (hf / 'model.safetensors').write_bytes(b'fixture')
            receipt = root / 'runs/ais-distributed-rl/job-123-abc'
            receipt.mkdir(parents=True)
            report = root / 'training.json'
            save(receipt / 'trainer.json', {'report': str(report)})
            save(report, {'passed': False, 'final_checkpoint': str(ckpt)})
            with self.assertRaises(ValueError):
                training_report(root, '123')
            save(report, {'passed': True, 'final_checkpoint': str(ckpt)})
            model, names = hf_export(training_report(root, '123'))
            failed = root / 'runs/ais-distributed-rl/job-122-abc'
            failed.mkdir()
            save(failed / 'trainer.json', {'report': str(report)})
            save(failed / 'result.json', {'passed': False})
            with self.assertRaisesRegex(ValueError, 'found 0'):
                training_report(root, '122')
            save(failed / 'result.json', {'passed': True})
            save(report, {'passed': True, 'final_checkpoint': str(ckpt), 'distributed_run': receipt.name})
            self.assertEqual(training_report(root, '123'), str(report))
            with self.assertRaisesRegex(ValueError, 'found 0'):
                training_report(root, '122')
            spec = local_model_spec(root, model, names)
            def stage(view):
                return prepare_weights('reproduced-rl', spec['model_revision'], model, model,
                                       root / view, None, spec['weight_record'])
            stage('first')
            self.assertEqual((root / 'first/model.safetensors').read_bytes(), b'fixture')
            save(hf / 'preprocessor_config.json', {'changed': True})
            with self.assertRaisesRegex(ValueError, 'metadata changed'):
                stage('second')

    def test_tracking_uses_driver_credentials_and_preserves_local_project(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            root = Path(tmp)
            token = 'wandb_v1_' + 'test' * 12
            (root / 'WANDB_API_KEY.txt').write_text('• ' + token + '\n')
            config = {'project_name': 'checkpoint-project'}
            configure_tracking(root, root / 'run', config)
            self.assertEqual((config['wandb_entity'], config['wandb_project']), ('wangjing07', 'cua-rl'))
            self.assertEqual(config['project_name'], 'checkpoint-project')
            self.assertEqual(os.environ['WANDB_MODE'], 'online')
            self.assertEqual(os.environ['WANDB_API_KEY'], token)
            self.assertNotIn(token, json.dumps(config))
