"""Paired mean-code rollouts on the four-room v3.0.0 cardinal graph.

Use --v3 for versions/v3.0.0 in the released source tree, --features for the
directory containing the four *.features.npy arrays, and --model for model_r2500.pt.
This script never changes the sampled data. It uses no renderer.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch

SCENES = ('FloorPlan1', 'FloorPlan201', 'FloorPlan301', 'FloorPlan401')
SHA = '9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class MeanCodes:
    """The original distribution and streams with both latent scales set to zero."""
    def __init__(self, model):
        self.model = model

    def __getattr__(self, k):
        return getattr(self.model, k)

    def encode(self, f):
        mu, scale = self.model.encode(f)
        return mu, torch.zeros_like(scale)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v3', type=Path, required=True)
    ap.add_argument('--features', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--recheck-sampled', action='store_true')
    cfg = ap.parse_args()
    ev = cfg.v3.resolve() / 'evaluation'
    sys.path.insert(0, str(ev))
    os.environ['VUSFA_ROOT'] = str(cfg.v3.resolve() / 'training')
    from grid_engine import load_model, rollout, yaw
    torch.set_num_threads(2)
    if cfg.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(512 * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    manifest = read(ev/'familiar_coverage_manifest.json')
    assert manifest['checkpoint_sha256'] == sha(cfg.model) == SHA
    assert manifest['evaluated_training_references'] == 19
    assert cfg.batch > 0
    cfg.output.mkdir(exist_ok=True, parents=True)
    base = load_model(cfg.model, cfg.device)
    model = MeanCodes(base)
    audit = dict(checkpoint_sha256=SHA, grid_engine_sha256=sha(ev/'grid_engine.py'),
                 batch=cfg.batch, device=cfg.device, torch_version=str(torch.__version__),
                 numpy_version=np.__version__, rooms={})
    for scene in SCENES:
        fn = scene+'.cardinal.mean.jsonl.gz'
        out = cfg.output / fn
        if out.exists():
            raise FileExistsError(f'Request a new --output directory. Already exists: {out}')
        for suffix in ('.geometry.npz','.cardinal.jobs.json','.cardinal.actor.jsonl.gz'):
            name = scene+suffix
            assert sha(ev/name) == manifest['sha256'][name]
        jobs = read(ev/(scene+'.cardinal.jobs.json'))
        with np.load(ev/(scene+'.geometry.npz')) as g:
            poses = g['poses']
            d = g['cardinal_cell_distances_m']
            refs = g['references']
            card = g['cardinal_transitions']
        nodes = np.r_[np.arange(0, len(poses), 6), refs[refs%6!=0]]
        inverse = {int(n):i for i,n in enumerate(nodes)}
        fp = cfg.features / (scene+'.features.npy')
        feat = np.load(fp, mmap_mode='r')[nodes]
        trans = np.zeros((len(nodes),4), np.int64)
        trans[:len(card)] = card[:,:4]
        trans[len(card):] = np.arange(len(card),len(nodes))[:,None]
        refidx = [inverse[g] for g in refs]
        def distance(a,b):
            return d[nodes[a]//24,nodes[b]//24]
        refdata = {}
        if cfg.recheck_sampled:
            with gzip.open(ev/(scene+'.cardinal.actor.jsonl.gz'), 'rt',encoding='utf8') as src:
                for r in map(json.loads, src):
                    refdata[r['experiment'],r['goal'],r['trial']] = r['actions']
            assert len(refdata) == len(jobs)
        checks = disagreements = 0
        pending = out.with_suffix('.pending')
        start = time.monotonic()
        with gzip.open(pending,'wt',encoding='utf8',compresslevel=6,newline='\n') as f:
            for first in range(0,len(jobs),cfg.batch):
                part = jobs[first:first+cfg.batch]
                local = [dict(j,goal=inverse[j['goal']],start=inverse[j['start']]) for j in part]
                if cfg.recheck_sampled:
                    ctrl = rollout(base,feat,poses[nodes],trans,local,distance,'actor',known=refidx)
                    for j,r in zip(part,ctrl,strict=True):
                        checks += 1
                        disagreements += int(refdata[j['experiment'],j['goal'],j['trial']] != r['actions'])
                rows = rollout(model,feat,poses[nodes],trans,local,distance,'actor',known=refidx)
                for j,r in zip(part,rows,strict=True):
                    r.update(goal=j['goal'],start=j['start'],method='mean')
                    path = nodes[r['state_ids']]
                    r['state_ids'] = path.tolist()
                    r['start_train_distances_m'] = d[j['start']//24,refs//24].tolist()
                    r['final_train_zone_ids'] = nodes[r['final_train_zone_ids']].tolist()
                    if 'cross_goal' in r:
                        cg = r['cross_goal']
                        r['cross_stop'] = bool(r['stop'] and d[path[-1]//24,cg//24] <= 1 and
                                               yaw(poses[path[-1],3],poses[cg,3]) < 25)
                    f.write(json.dumps(r,separators=(',',':'))+'\n')
                print(scene,first+len(part),'/',len(jobs),'seconds',round(time.monotonic()-start,1),
                      'sampled disagreement',disagreements,'/',checks,flush=True)
        pending.replace(out)
        audit['rooms'][scene]=dict(n=len(jobs),features_sha256=sha(fp),sampled_rechecks=checks,
                                    sampled_sequence_mismatches=disagreements)
    if cfg.device=='cuda':
        audit['max_torch_reserved_bytes']=torch.cuda.max_memory_reserved()
    (cfg.output/'inference_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    print(json.dumps(audit),flush=True)


if __name__=='__main__':
    main()
