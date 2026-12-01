"""Select operation-matched, CPU-tested rows without changing the screened task archive."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from ais_vm_check import ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_main_rows(rows, desc, gate_path, runtime):
    config_bytes = gate_path.read_bytes()
    config = json.loads(config_bytes)
    def evidence(key):
        ref = config[key]
        path = ROOT / ref['path']
        if sha(path) != ref['sha256']:
            raise ValueError(f'{key} evidence changed: {path}')
        return path

    report = json.loads(evidence('preflight').read_bytes())
    operations = json.loads(evidence('operations').read_bytes())
    batch = desc['sha256']
    if (report['batch_sha256'] != batch or config['batch_sha256'] != batch
            or report['control_zip_sha256'] != sha(evidence('controls'))
            or any(report['runtime_sha256'][key] != runtime[key] for key in ('worker', 'fixtures'))):
        raise ValueError('Main-screen evidence does not match the batch or runtime')
    proven = {}
    for item in report['tasks']:
        idx = item['task_index']
        if idx in proven:
            raise ValueError(f'Duplicate preflight result: {idx}')
        cases = item['cases']
        kinds = {c['kind'] for c in cases}
        proven[idx] = (item['status'] == 'passed' and kinds == {'untouched','correct','equivalent','wrong'}
                       and all(c['passed'] is True and type(c['score']) in (int,float)
                               and (c['score'] == 0 if c['kind']=='untouched' else
                                    0 <= c['score'] < 1 if c['kind']=='wrong' else c['score']==1) for c in cases))
    catalogue = {r['task_index']:r for r in rows}
    splits = json.loads((ROOT/'configs/research-splits/manifest.json').read_bytes())['splits']
    from ais_reviewed_grpo import DEFAULT
    formal = [json.loads(l) for l in DEFAULT.read_bytes().splitlines()]
    admitted = {r['task_index'] for r in formal}
    main_families = {r['task_index'].rsplit('_', 3)[0].rsplit('_', 1)[1]
                     for r in formal if r['selection_role']=='main'}
    seen, selected = set(), []
    for op in operations:
        idx = op['task_index']
        if idx in seen or idx not in catalogue:
            raise ValueError(f'Duplicate or unknown operation review: {idx}')
        seen.add(idx)
        row = catalogue[idx]
        if not proven.get(idx) or idx in admitted or idx == desc['canary']:
            continue
        seed = row['base_id']
        trace = ROOT / op['original_trace']
        if (op['official_sha256'] != row['official_sha256'] or op['base_id'] != seed
                or not op['operation'].strip() or trace.parent.name != seed or sha(trace)!=op['trace_sha256']
                or not 0 <= float(trace.with_name('result.txt').read_text()) < 1
                or [s for s,g in splits.items() if seed in g['base_ids']] != ['train']):
            raise ValueError(f'Invalid seed or operation evidence: {idx}')
        selected.append(row)
    if not selected:
        raise ValueError('No operation-matched tasks passed preflight; no sampling is needed')
    # Give each family a turn before dispatching its second variant.
    counts = Counter()
    ordered = []
    for r in selected:
        seed = r['base_id']
        ordered.append((counts[seed], seed in main_families, r['task_index'], r))
        counts[seed] += 1
    kept = [catalogue[desc['canary']], *[r for _,_,_,r in sorted(ordered)]]
    return kept, dict(source_tasks=len(rows), tasks=len(kept), new_tasks=len(selected),
                      new_with_skill_hint=sum(bool(r.get('skill_hint')) for r in selected),
                      families=len({r['base_id'] for r in kept}), applications=dict(Counter(r['app'] for r in kept)),
                      selected_ids=[r['task_index'] for r in kept],
                      main_queue_sha256=hashlib.sha256(config_bytes).hexdigest(), preflight_passed=len(selected),
                      preflight_tested=len(proven))
