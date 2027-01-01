"""Pack all trajectories from a registered mean replay, preserving the baseline labelling."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parents[1] / 'v3.0.0' / 'unseen'
SCENES = ['FloorPlan' + str(i) for i in (2, 3, 202, 203, 302, 303, 402, 403)]


def key(r):
    return r['scene'], r.get('arm', 'cardinal'), r['goal'], r['trial']


def records(path):
    with gzip.open(path, 'rt', encoding='utf8') as stream:
        yield from map(json.loads, stream)


def dump(path, rows):
    with path.open('wb') as f, gzip.GzipFile(filename='', fileobj=f, mode='wb', mtime=0, compresslevel=5) as stream:
        for r in rows:
            stream.write((json.dumps(r, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8'))


def pack(opt):
    dest = opt.output / 'traces'
    dest.mkdir(parents=True, exist_ok=True)
    for scene in SCENES:
        for ip, op in [('fullnative', 'native'), ('cardinal', 'cardinal')]:
            if opt.protocol != 'both' and opt.protocol != op:
                continue
            plan = list(records(opt.baseline / 'plans' / (scene + '.' + ip + '.jsonl.gz')))
            file = opt.replay / (scene + '.' + ip + '.mean.jsonl')
            with file.open(encoding='utf8') as f:
                data = list(map(json.loads, f))
            assert len(data) == len(plan) == len(set(map(key, data)))
            index = {key(r): r for r in data}
            assert all(index[key(p)]['method'] == 'mean' and all(index[key(p)][k] == x for k, x in p.items()) for p in plan)
            dump(dest / (scene + '.' + op + '.jsonl.gz'), (index[key(p)] for p in plan))
            print(scene, op, len(plan), flush=True)
    if opt.protocol == 'cardinal':
        return
    # The pre-existing paired familiar diagnostic has all old non-overlap runs.
    # Retain exactly the distinct 120 controls used by the original 240 matches.
    old = {(r['scene'], r['goal'], r['trial']): r for r in records(opt.baseline / 'traces' / 'familiar_matched.jsonl.gz')}
    controls = {}
    for scene in ['FloorPlan1', 'FloorPlan201', 'FloorPlan301', 'FloorPlan401']:
        with (opt.controls / (scene + '.control.mean.jsonl')).open(encoding='utf8') as f:
            for r in map(json.loads, f):
                k = r['scene'], r['goal'], r['trial']
                if r['experiment'] != 'heldout' or k not in old:
                    continue
                assert k not in controls and r['method'] == 'mean' and not r['possible_overlap']
                assert all(r[field] == old[k][field] for field in ['seed', 'start', 'group', 'similarity'])
                controls[k] = r
    assert len(controls) == 120 and controls.keys() == old.keys()
    dump(dest / 'familiar_matched.jsonl.gz', (controls[k] for k in sorted(controls)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--replay', type=Path, required=True)
    ap.add_argument('--controls', type=Path)
    ap.add_argument('--baseline', type=Path, default=DEFAULT)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--protocol', choices=['both', 'native', 'cardinal'], default='both')
    opt = ap.parse_args()
    if opt.protocol != 'cardinal' and not opt.controls:
        ap.error('native packing requires --controls')
    pack(opt)
