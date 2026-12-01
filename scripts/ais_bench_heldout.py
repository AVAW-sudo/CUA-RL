"""Run one evaluation rollout per frozen dev/test variant through its RL-task verifier."""
import json
import os
from pathlib import Path
import tempfile

from ais_dataset_screen import checked_score
from ais_frontier import collector_services
from ais_vm_check import ROOT, save
from checkpoint_specs import checkpoint_spec


def heldout_tasks(split):
    base = ROOT / 'configs/research-splits'
    sets = json.loads((base / 'manifest.json').read_text())['splits']
    groups = json.loads((base / f'{split}-examples.json').read_text())
    ids = json.loads((base / f'{split}-indices.json').read_text())
    lookup = {i: f'{app}/{i.removeprefix(app + "_")}' for app, values in groups.items() for i in values}
    families = set(sets[split]['base_ids'])
    if (len(ids) != len(set(ids)) or set(ids) != set(lookup) or set(ids) != set(sets[split]['task_indices'])
            or any(families.intersection(v['base_ids']) or set(ids).intersection(v['task_indices'])
                   for k, v in sets.items() if k != split)):
        raise ValueError(f'Inconsistent or overlapping held-out split: {split}')
    return [lookup[i] for i in ids]


def run_heldout(out, shard, rank):
    ids = [task.replace('/', '_', 1) for task in shard['tasks']]
    indices = out / 'indices.json'
    save(indices, ids)
    target = out / 'released'
    target.mkdir(exist_ok=True)
    services = Path(tempfile.mkdtemp(prefix='service-', dir=out))
    lanes = int(os.environ.get('CUA_SFT_DESKTOPS', '2'))
    if not 1 <= lanes <= 8:
        raise ValueError('Expected 1..8 evaluation desktops per rank')
    protocol_path = target / 'episodes/protocol.json'
    try:
        with collector_services(services, indices, set(ids), {'rank': rank}, lanes, eval_split=shard['benchmark'],
                                checkpoint=shard['checkpoint']) as collect:
            collect(target, indices)
    except Exception:
        if protocol_path.is_file():
            save_heldout_scores(target, shard, ids, protocol_path)
        raise
    save_heldout_scores(target, shard, ids, protocol_path)


def save_heldout_scores(target, shard, ids, protocol_path):
    protocol = json.loads(protocol_path.read_text())
    spec = checkpoint_spec(ROOT, shard['checkpoint'])
    if (protocol['runs_per_task'] != 1 or protocol['model_revision'] != spec['model_revision']
            or [s['served_model_name'] for s in protocol['services']] != [spec['served_model_name']]):
        raise ValueError('Held-out episodes must use the selected checkpoint and one rollout per task')
    rows = []
    for task, task_id in zip(shard['tasks'], ids):
        domain, identifier = task.split('/')
        slot = target / 'episodes' / task_id / '1'
        row = {'domain': domain, 'id': identifier, 'task_index': task_id, 'directory': str(slot)}
        if (slot / 'result.json').is_file():
            terminal = checked_score(slot, task_id, 1, protocol)
            row.update(status='completed', score=terminal['raw_reward'])
        else:
            attempts = sorted(slot.glob('attempt-*.json'))
            reason = json.loads(attempts[-1].read_text()).get('error') if attempts else None
            row.update(status='infrastructure_error', score=None, errors=[reason or 'No terminal score'])
        rows.append(row)
    save(target / 'summary.json', {'expected': len(ids), 'scored': sum(r['score'] is not None for r in rows), 'tasks': rows})
