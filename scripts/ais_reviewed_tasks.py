"""Add reviewed generated OSWorld tasks to a worker serving the mixed training list."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
APPROVALS = ROOT / 'configs/dataset-screen/reviewed-generated.json'
BATCHES = ROOT.parents[1] / 'ENV/cache/ais-generated-screen'


def training_catalogue():
    splits = ROOT / 'configs/research-splits'
    groups = json.loads((splits / 'train-examples.json').read_bytes())
    partition = json.loads((splits / 'manifest.json').read_bytes())['splits']
    training = set(partition['train']['base_ids'])
    held_out = set(partition['dev']['base_ids']) | set(partition['test']['base_ids'])
    approved = json.loads(APPROVALS.read_bytes())
    for task in approved['tasks']:
        family, suffix = task.rsplit('_task_verify_', 1)
        app, seed = family.rsplit('_', 1)
        if not suffix.isdecimal() or seed not in training or seed in held_out or task in groups[app]:
            raise ValueError(f'Invalid supplemental training task: {task}')
        groups[app].append(task)
    return groups, approved


def mixed_worker_data(stage, data, groups, approved):
    """Use the existing rl_tasks loader with only the selected task definitions and judge exports."""
    digest = approved['batch_sha256']
    blob = (BATCHES / (digest + '.zip')).read_bytes()
    release = json.loads((ROOT / 'configs/sources.lock.json').read_bytes())['training_data']['revision']
    if hashlib.sha256(blob).hexdigest() != digest or approved['revision'] != release:
        raise ValueError('Reviewed generated batch differs from its pinned release')

    tasks = stage / 'osworld/rl_tasks'
    judges = stage / 'osworld/judge_functions/rl_tasks'
    judges.mkdir(parents=True)
    (judges / 'cua_original_judges').symlink_to((data / 'osworld/judge_functions/rl_tasks').resolve(strict=True), target_is_directory=True)
    exports = {'verigen_getters': set(), 'verigen_metrics': set()}
    with ZipFile(BytesIO(blob)) as batch:
        roster = {r['task_index']: r for r in json.loads(batch.read('roster.json'))}
        for app, indices in groups.items():
            if not indices:
                continue
            (tasks / app).mkdir(parents=True)
            for index in indices:
                name = index.removeprefix(app + '_') + '.json'
                target = tasks / app / name
                if index not in approved['tasks']:
                    target.symlink_to((data / 'osworld/rl_tasks' / app / name).resolve(strict=True))
                    continue
                row = roster[index]
                if row['app'] != app or row['official_sha256'] != approved['tasks'][index]:
                    raise ValueError(f'Unexpected source for {index}')
                raw = batch.read(row['source_path'])
                task = json.loads(raw)
                if (app + '_' + task['new_id'] != index or task['id'] != row['base_id']
                        or task['new_id'].rsplit('_task_verify_', 1)[0] != task['id']):
                    raise ValueError(f'Wrong registered task or fixture ID: {index}')
                target.write_bytes(raw)
                ev = task['evaluator']
                exports['verigen_metrics'].add(ev['func'])
                exports['verigen_getters'].add('get_' + ev['result']['type'])
                if ev.get('expected') and ev['expected']['type'] != 'rule':
                    exports['verigen_getters'].add('get_' + ev['expected']['type'])

        prefix = 'osworld/judge_functions/generated_tasks/'
        for name in batch.namelist():
            if name.startswith(prefix) and name.endswith('.py'):
                local = judges / 'cua_generated_judges' / name.removeprefix(prefix)
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(batch.read(name))

    # The two official releases use identical Python package names. Expose all
    # original exports and only the reviewed additions via distinct namespaces.
    for package, additions in exports.items():
        wrapper = judges / package
        wrapper.mkdir()
        (wrapper / '__init__.py').write_text(
            f'from cua_original_judges.{package} import *\n'
            f'from cua_original_judges.{package} import __all__ as original_names\n'
            f'from cua_generated_judges.{package} import {", ".join(sorted(additions))}\n'
            f'__all__ = [*original_names, *{sorted(additions)!r}]\n')
    return stage
