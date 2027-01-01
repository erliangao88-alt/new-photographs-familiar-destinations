"""Recompute the full native walking-distance arrays without a running Player."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import shapely

from pack import ROOT, SCENES, DEFAULT, records
from reproduce import verify

sys.path.insert(0, str(Path(os.environ['VUSFA_ROOT']).resolve()))
from vusfa.env.fine_distance_field import CollisionField


def audit(base, data, scene):
    verify(base, ['geometry/' + scene + '.field.npz', 'geometry/' + scene + '.npz'])
    with np.load(base / 'geometry' / (scene + '.field.npz')) as f:
        field = CollisionField(shapely.from_wkb(f['boundary'].tobytes()), f['vertices'],
                               f['graph'], f['origin'], float(f['spacing']))
    with np.load(base / 'geometry' / (scene + '.npz')) as f:
        poses = f['poses']
    episodes = frames = 0
    max_error = 0.
    for r in records(data / 'traces' / (scene + '.native.jsonl.gz')):
        path = np.array(r['poses_xzyaw'], dtype=np.float32)
        xz, index = np.unique(path[:, :2], axis=0, return_inverse=True)
        query = np.zeros((len(xz), 4), dtype=np.float32)
        query[:, [0, 2]] = xz
        d = field.many(query, np.broadcast_to(poses[r['goal']], query.shape))[index.reshape(-1)]
        saved = np.array(r['distances_m'])
        assert len(d) == len(saved) == len(r['actions']) + 1
        max_error = max(max_error, float(np.abs(d - saved).max()))
        for radius in [1., .5, .25]:
            assert np.array_equal(d <= radius, saved <= radius)
        episodes += 1
        frames += len(d)
    assert max_error < .0001
    return dict(episodes=episodes, poses=frames, max_abs_distance_error_m=max_error)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path, default=DEFAULT)
    ap.add_argument('--data', type=Path, default=ROOT)
    ap.add_argument('--output', type=Path, default=ROOT / 'checks/geometry_audit.json')
    opt = ap.parse_args()
    totals = {}
    for scene in SCENES:
        totals[scene] = {tag: audit(opt.baseline, d, scene)
                         for tag, d in [('sampled', opt.baseline), ('mean', opt.data)]}
        print(scene, totals[scene], flush=True)
    for key in ['sampled', 'mean']:
        assert sum(r[key]['episodes'] for r in totals.values()) == 1680
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    opt.output.write_text(json.dumps(totals, indent=2) + '\n', encoding='utf8')
