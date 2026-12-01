"""Freeze an offline OSWorld screening batch from the pinned VeriGen release."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import unquote
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from ais_vm_check import ROOT, save
from build_overnight_screen import normalized, skill_match

DESCRIPTOR = ROOT / 'configs/dataset-screen/generated-osworld.json'
NIGHT_DESCRIPTOR = DESCRIPTOR.with_name('generated-osworld-night.json')
CACHE = ROOT.parent.parent / 'ENV/cache/ais-generated-screen'
CANARY = 'libreoffice_calc_21df9241-f8d7-4509-b7f1-37e501a823f7_task_verify_3'
FILES = 'https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/'
OFFICE = {'libreoffice_calc', 'libreoffice_writer', 'libreoffice_impress', 'multi_apps'}
GENERATED = 'osworld/generated_tasks/'
JUDGES = 'osworld/judge_functions/generated_tasks/'


def read(path):
    return json.loads(path.read_bytes())


def judge_key(task):
    # Paraphrases from one seed often use exactly the same terminal check.
    ev = task['evaluator']
    return (task['id'], json.dumps([ev.get(k) for k in ('func', 'result', 'expected', 'options', 'conj')], sort_keys=True))


def cached_setup(task, assets):
    for step in task.get('config', []) + task['evaluator'].get('postconfig', []):
        if step['type'] == 'download':
            for f in step['parameters']['files']:
                url = f['url']
                if not url.startswith(FILES) or task['id'] not in assets.get(unquote(url[len(FILES):]), ()):
                    return False
        elif 'http://' in str(step) or 'https://' in str(step):
            return False
    return True


def put(output, path, data):
    output.writestr(ZipInfo(path), data, compress_type=ZIP_DEFLATED)


def build(limit, *, overnight=False):
    lock = read(ROOT / 'configs/sources.lock.json')['training_data']
    split = read(ROOT / 'configs/research-splits/manifest.json')['splits']
    train = set(split['train']['base_ids'])
    held = set(split['dev']['base_ids']) | set(split['test']['base_ids'])
    candidates = ROOT / 'runs/ais-screen-followup/23623393/prompts-reviewed.jsonl'
    confirmed = {r['task_index'].split('_traj_verify_')[0].rsplit('_', 1)[1]
                 for line in candidates.read_text().splitlines()
                 if (r := json.loads(line))['selection_role'] == 'main'}
    audit = ROOT / 'runs/dataset-screening/weak-skills-20261125/index.jsonl'
    weak = {r['base'] for line in audit.read_text().splitlines()
            if (r := json.loads(line))['seed_score'] is not None and r['seed_score'] < 1}
    assets = {r['path']: r['task_ids'] for r in read(ROOT / 'reports/sft-osworld-setup-assets.json')['files']
              if r['archived_hash_verified']}
    seen_text, seen_judges = set(), set()
    for p in (ROOT / 'SCALE-CUA/osworld_eval/evaluation_examples/examples').glob('*/*.json'):
        seen_text.add(normalized(read(p)['instruction']))
    groups = defaultdict(list)
    previous_paths = set()
    if overnight:
        previous = read(DESCRIPTOR)
        blob = (CACHE / (previous['sha256'] + '.zip')).read_bytes()
        if hashlib.sha256(blob).hexdigest() != previous['sha256'] or previous['revision'] != lock['revision']:
            raise ValueError('Previous generated batch does not match the pinned release')
        with ZipFile(CACHE / (previous['sha256'] + '.zip')) as batch:
            previous_paths = {r['source_path'] for r in json.loads(batch.read('roster.json'))}
    CACHE.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        archive = Path(tmp) / 'release.zip'
        subprocess.run(['git', '-C', str(ROOT / 'data/ScaleCUA'), 'archive', '--format=zip', '-o', str(archive),
                        lock['revision'], 'osworld/rl_tasks', GENERATED.rstrip('/'), JUDGES.rstrip('/')], check=True)
        with ZipFile(archive) as src:
            for name in src.namelist():
                if name.startswith('osworld/rl_tasks/') and name.endswith('.json'):
                    r = json.loads(src.read(name))
                    seen_text.add(normalized(r['instruction']))
                    seen_judges.add(judge_key(r))
            for name in sorted(src.namelist()):
                p = Path(name)
                if not name.startswith(GENERATED) or p.suffix != '.json' or p.parent.name not in OFFICE:
                    continue
                raw = src.read(name)
                task = json.loads(raw)
                seed = task['id']
                app = p.parent.name
                if seed not in train or seed in held or seed not in weak | confirmed:
                    continue
                instruction = task['instruction']
                text = normalized(instruction)
                if text in seen_text or task.get('proxy') or not cached_setup(task, assets):
                    continue
                ev = task['evaluator']
                # Use local desktop tasks with a concrete, single terminal metric and result.
                if (not isinstance(ev.get('func'), str) or ev['func'] == 'infeasible'
                        or not isinstance(ev.get('result'), dict) or not ev['result'].get('type')
                        or re.search(r'https?://|\b(online|internet|send an email|password|malware|exploit)\b', text)):
                    continue
                skill = skill_match(dict(domain=app, instruction=instruction))
                if not skill and seed not in confirmed:
                    continue
                if p.stem != seed + '_' + task['new_id'] and p.stem != task['new_id']:
                    raise ValueError(f'Unexpected upstream ID in {name}')
                i = app + '_' + p.stem
                order = (i != CANARY, not skill, task.get('metadata', {}).get('aug_method') == 'paraphrase',
                         hashlib.sha256(i.encode()).hexdigest())
                groups[seed].append((order, name, task, skill))
            ordered = []
            for group in groups.values():
                group.sort(key=lambda x: x[0])
            # Visit different seed families before taking their second and subsequent variants.
            for depth in range(max(map(len, groups.values()))):
                wave = sorted((g[depth] for g in groups.values() if len(g) > depth), key=lambda x: x[0])
                for _, name, task, skill in wave:
                    text, key = normalized(task['instruction']), judge_key(task)
                    if text in seen_text or key in seen_judges:
                        continue
                    seen_text.add(text)
                    seen_judges.add(key)
                    ordered.append((name, task, skill))
                    if len(ordered) == limit:
                        break
                if len(ordered) == limit:
                    break
            rows = []
            if overnight:
                if not previous_paths.issubset({name for name, _, _ in ordered}):
                    raise ValueError('Previous generated roster is outside the current pool')
                # Repeat the known canary to validate the new desktop registration.
                # Stable sorting preserves the family rotation inside each priority group.
                fresh = [item for item in ordered if item[0] not in previous_paths]
                ordered = [ordered[0], *sorted(fresh, key=lambda item: not item[2])]
            path = Path(tmp) / 'batch.zip'
            with ZipFile(path, 'w') as output:
                for name, task, skill in ordered:
                    p = Path(name)
                    i = p.parent.name + '_' + p.stem
                    rows.append(dict(task_index=i, app=p.parent.name, base_id=task['id'], prompt=task['instruction'],
                                     source_path=name, official_sha256=hashlib.sha256(src.read(name)).hexdigest(),
                                     skill_hint=skill, purpose='first_four', role='main'))
                    # The upstream worker keys on new_id alone within each application.
                    # Keep id intact: guest setup uses it to look up the original fixture.
                    put(output, name, json.dumps(dict(task, new_id=p.stem), ensure_ascii=False).encode())
                for name in sorted(src.namelist()):
                    if name.startswith(JUDGES) and name.endswith('.py'):
                        put(output, name, src.read(name))
                put(output, 'roster.json', json.dumps(rows, ensure_ascii=False).encode())
            if (limit is not None and len(rows) != limit) or rows[0]['task_index'] != CANARY:
                raise ValueError('Insufficient eligible rows or missing canary')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            path.replace(CACHE / (digest + '.zip'))
    descriptor = dict(revision=lock['revision'], sha256=digest, source='osworld/generated_tasks',
                      canary=CANARY, tasks=len(rows), families=len({r['base_id'] for r in rows}),
                      applications=dict(Counter(r['app'] for r in rows)))
    if overnight:
        descriptor.update(new_tasks=len(rows) - 1, previous_batch_sha256=previous['sha256'],
                          new_with_skill_hint=sum(bool(r['skill_hint']) for r in rows[1:]))
    save(NIGHT_DESCRIPTOR if overnight else DESCRIPTOR, descriptor)
    print(json.dumps(descriptor, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--limit', type=int, default=256)
    group.add_argument('--overnight', action='store_true', help='Freeze remaining candidates plus the known canary')
    args = parser.parse_args()
    build(None if args.overnight else args.limit, overnight=args.overnight)
