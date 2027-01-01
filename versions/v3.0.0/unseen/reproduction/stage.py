"""Create a fresh, writable simulation workspace from the portable evidence."""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE.parent
SCENES=[f'FloorPlan{i}' for i in (2,3,202,203,302,303,402,403)]

def rows(path):
    with gzip.open(path,'rt',encoding='utf8') as stream:
        return [json.loads(line) for line in stream]

def stage(dest,mode):
    if dest.exists() or dest.is_relative_to(EVIDENCE):
        raise SystemExit('Choose a new directory outside the evidence bundle.')
    source=json.loads((HERE/'source_sha256.json').read_bytes())
    for name,hashes in source.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=hashes['packaged_sha256']:
            raise ValueError('Modified simulation source '+name)
    out=dest/'unseen'; ev=dest/'evaluation'
    for folder in ('unseen','evaluation'):
        shutil.copytree(HERE/folder,dest/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(HERE/'freeze.json',dest/'freeze.json')
    for p in (HERE/'registration_inputs').iterdir():shutil.copyfile(p,ev/p.name)
    baseline=rows(EVIDENCE/'traces'/'familiar_matched.jsonl.gz')
    for scene in sorted({r['scene'] for r in baseline}):
        with (ev/(scene+'.native.actor.jsonl')).open('w',encoding='utf8') as stream:
            for r in baseline:
                if r['scene']==scene:stream.write(json.dumps(r,separators=(',',':'))+'\n')
    if mode=='registered':
        for scene in SCENES:
            with np.load(EVIDENCE/'features'/(scene+'.npz'),allow_pickle=False) as data:
                np.save(out/(scene+'.features.npy'),data['features'])
            with np.load(EVIDENCE/'geometry'/(scene+'.npz'),allow_pickle=False) as data:
                np.savez(out/(scene+'.graph.npz'),poses=data['poses'],transitions=data['transitions'])
            shutil.copyfile(EVIDENCE/'geometry'/(scene+'.field.npz'),out/(scene+'.field.npz'))
            for arm in ('cardinal','fullnative'):
                plan=rows(EVIDENCE/'plans'/(scene+'.'+arm+'.jsonl.gz'))
                (out/(scene+'.'+arm+'.jobs.json')).write_text(json.dumps(plan,separators=(',',':')),encoding='utf8')
                if arm=='fullnative':
                    matched=[{k:v for k,v in r.items() if k!='arm'} for r in plan if r['arm']=='matched']
                    (out/(scene+'.native.jobs.json')).write_text(json.dumps(matched,separators=(',',':')),encoding='utf8')
    print(str(dest))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dest',type=Path,required=True)
    ap.add_argument('--mode',choices=('registered','capture'),default='registered')
    args=ap.parse_args()
    stage(args.dest.expanduser().resolve(),args.mode)
