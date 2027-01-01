"""Produce final immutable familiar-room metrics and a portable coverage manifest."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile
from collections import Counter
from prepare import HERE,read,write
from analyze import SCENES,run as summarize,readrows
from audit import run as audit
from native_estimates import aggregate
from reproduce_familiar import run as validate
from controller_pairs import run as comparisons

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def finish():
    qa={}
    for protocol,method,exp in [('native','actor',-1),('native','sf',0),('cardinal','actor',0),('cardinal','sf',0)]:
        qa[protocol+'/'+method]=validate(HERE,protocol,method,exp)
    qa['native/mean']=validate(HERE,'native','mean',0)
    aggregate(-1)
    os.replace(HERE/'native.actor.tier-1.json',HERE/'native.actor.census.json')
    summarize('native_census','actor'); audit('native_census','actor')
    metrics=read(HERE/'native.actor.census.json')
    assert metrics['trials']==26900 and metrics['goals']==2690
    write(HERE/'final_portable_qa.json',qa)
    corpus=[];scene_counts={}
    for sc in SCENES:
        gallery=read(HERE/(sc+'.gallery.json'))
        known=sum(r['group']=='known' for r in gallery)
        withheld=len(gallery)-known
        core=qa['native/actor']['scene_counts'][sc]
        assert core==50*known+10*withheld+80
        scene_counts[sc]=dict(gallery_heldout=withheld,known_references=known,native_heldout_actor=10*withheld,
            native_known_actor=50*known,paired_swap_arms=80,native_actor_total=core,
            native_sf_paired=qa['native/sf']['scene_counts'][sc],cardinal_actor_total=qa['cardinal/actor']['scene_counts'][sc],
            cardinal_sf_paired=qa['cardinal/sf']['scene_counts'][sc])
        for fn in ['geometry.npz','calibration.json','gallery.json','native.jobs.json','cardinal.jobs.json','expanded.jobs.json','native.mean.jsonl','control.mean.jsonl',
                   'native.actor.jsonl','native.sf.jsonl','expanded.actor.jsonl','cardinal.actor.jsonl.gz','cardinal.sf.jsonl.gz']:
            corpus.append(HERE/(sc+'.'+fn))
    extra=['FAMILIAR_REPRODUCTION.md','reproduce_familiar.py','final_portable_qa.json','native.actor.census.json','native_census.actor.summary.json',
           'native_census.actor.audit.json','native.actor.summary.json','native.sf.paired640.summary.json','native.sf.paired640.audit.json',
           'cardinal.actor.summary.json','cardinal.sf.summary.json','cardinal.actor.audit.json','cardinal.sf.audit.json',
           'paired_controller_contrasts.json','stochastic_policy_qa.json','visual_feature_qa.json','cardinal_goal_attainability.json','opposite_retrospective.json']
    extra+=['additional_checks.py','additional_checks.json','known_destinations.csv','trial_cells.csv','mean_pairs.csv','overlap_sensitivity.csv']
    extra+=['first_decision.py','first_decision.json','paired_mean_summary.json','compare_decisions.py']
    extra+=['swap_specificity.py','swap_specificity.json']
    corpus.extend(HERE/name for name in extra)
    manifest={'round':2500,'environment_steps':20480000,
              'checkpoint_sha256':'9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e',
              'training_targets':20,'evaluated_training_references':19,'heldout_targets':2690,'trials_per_heldout_target':10,
              'scene_coverage':scene_counts,'evaluation_unit':'one frozen-policy episode per registered goal, start and seed',
              'checks':'Exact unique key, start and seed coverage; active STOP and reach rescored at three radii; all cardinal transitions replayed; native navigable distances taken from recorded fields; paired Actor/SF trials matched.',
              'sha256':{p.name:sha(p) for p in corpus}}
    write(HERE/'familiar_coverage_manifest.json',manifest)
    corpus.append(HERE/'familiar_coverage_manifest.json')
    bundle=HERE/'familiar_reproduction.zip'
    scratch=bundle.with_suffix('.partial')
    with zipfile.ZipFile(scratch,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as out:
        for p in corpus:out.write(p,p.name)
    scratch.replace(bundle)
    with zipfile.ZipFile(bundle) as f:assert f.testzip() is None
    print('Validated',scene_counts,'archive bytes',bundle.stat().st_size,'sha256',sha(bundle),flush=True)
if __name__=='__main__':finish()



