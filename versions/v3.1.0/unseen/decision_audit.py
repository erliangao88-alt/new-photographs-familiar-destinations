"""Check the mean Actor without latent draws, and rerun the sampled v3.0.0 Actor.

This optional check uses the staged v3.0.0 grid_engine.py, the external
training package and checkpoint. No Player and no RGB frames are needed.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from pack import ROOT, SCENES, DEFAULT, records, key


@torch.inference_mode()
def run(model, scene, opt):
    from grid_engine import rollout
    base = opt.baseline
    dev = next(model.parameters()).device
    with np.load(base / 'geometry' / (scene + '.npz')) as geo:
        p, trans, d = geo['poses'], geo['transitions'], geo['cardinal_m']
    with np.load(base / 'features' / (scene + '.npz')) as arrays:
        f = arrays['features']
    jobs = list(records(base / 'plans' / (scene + '.cardinal.jsonl.gz')))
    filename = scene + '.cardinal.jsonl.gz'
    sampled = {key(r): r['actions'] for r in records(base / 'traces' / filename)}
    mean = {key(r): r['actions'] for r in records(opt.data / 'traces' / filename)}
    assert len(jobs) == len(sampled) == len(mean)
    distance = lambda u, v: d[np.asarray(u) // 4, np.asarray(v) // 4]
    f_gpu = torch.as_tensor(f, device=dev)
    mu, _ = model.encode(f_gpu[:, None, :])
    checks = dict(trials=len(jobs), sampled_steps=0, sampled_errors=0, mean_steps=0, mean_errors=0)
    for first in range(0, len(jobs), 768):
        batch = jobs[first:first+768]
        for r in rollout(model, f, p, trans, batch, distance):
            checks['sampled_steps'] += len(r['actions'])
            checks['sampled_errors'] += int(sampled[key(r)] != r['actions'])
        # Independent direct mean path. No stochastic gate or encoding hook.
        ids, which = np.unique([j['goal'] for j in batch], return_inverse=True)
        target, _ = model.encode(f_gpu[ids, None, :])
        starts = np.array([j['start'] for j in batch])
        actions = np.full((len(batch), 500), -1, dtype=np.int32)
        u = np.zeros((len(batch), 500))
        for i, j in enumerate(batch):
            a = mean[key(j)]
            actions[i, :len(a)] = a
            u[i] = np.random.default_rng(j['seed']).random(500)
        allowed = np.ones((len(batch), 5), dtype=bool)
        for t in range(500):
            live = np.flatnonzero(actions[:, t] >= 0)
            if not len(live):
                break
            indices = starts[live]
            sc, psi = model._scene_and_successor(mu[indices], target[which[live]])
            logits = model.policy_head(model.policy_inputs(sc, psi))
            logits[~torch.as_tensor(allowed[live], device=dev)] = -1.e9
            cumulative = logits.softmax(1).double().cumsum(1)
            cdf = (cumulative / cumulative[:, -1:]).cpu().numpy()
            predicted = (cdf <= u[live, t, None]).sum(1)
            a = actions[live, t]
            checks['mean_errors'] += int((a != predicted).sum())
            checks['mean_steps'] += len(live)
            after = np.where(a == 4, indices, trans[indices, np.minimum(a, 3)])
            blocked = (a < 2) & (indices == after)
            allowed[live[blocked], a[blocked]] = False
            allowed[live[~blocked]] = True
            starts[live] = after
    return checks


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--staged', type=Path, required=True, help='parent of staged evaluation and unseen directories')
    ap.add_argument('--baseline', type=Path, default=DEFAULT)
    ap.add_argument('--data', type=Path, default=ROOT)
    ap.add_argument('--output', type=Path, default=ROOT / 'checks/decision_audit.json')
    opt = ap.parse_args()
    sys.path.insert(0, str(opt.staged / 'evaluation'))
    from grid_engine import load_model
    torch.set_num_threads(2)
    model = load_model()
    totals = {}
    for name in SCENES:
        totals[name] = run(model, name, opt)
        print(name, totals[name], flush=True)
    opt.output.parent.mkdir(exist_ok=True, parents=True)
    opt.output.write_text(json.dumps(totals, indent=2) + '\n', encoding='utf8')
    assert sum(row['trials'] for row in totals.values()) == 58640
    assert all(row['sampled_errors'] == row['mean_errors'] == 0 for row in totals.values())
