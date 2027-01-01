"""Build a self-contained read-only data bundle for the new-layout evaluation."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
import os
from pathlib import Path
import numpy as np
from PIL import Image
from prepare_unseen import HERE,EVAL,ROOT,THOR,SCENES,OLD,read,write,cardinal_distance

EXPORT=HERE/"export"

def gzip_jsonl(dest,rows):
    with gzip.GzipFile(filename=str(dest),mode="wb",compresslevel=6,mtime=0) as stream:
        for row in rows:stream.write((json.dumps(row,separators=(',',':'))+'\n').encode('utf8'))

def lines(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)

def frozen_hash(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def pixel_hashes():
    for scene in SCENES:
        archived=HERE/'archive'/(scene+'.rgb_hashes.jsonl.gz')
        if archived.exists():
            shutil.copy(archived,EXPORT/'provenance'/archived.name)
            continue
        if scene=='FloorPlan202':
            with np.load(THOR/'locobot_vector_rooms'/(scene+'.npz')) as d:rgb=d['rgb']
        else:
            rgb=np.load(HERE/(scene+'.rgb.npy'),mmap_mode='r')
        rows=({'goal':i,'sha256':hashlib.sha256(img.tobytes()).hexdigest()} for i,img in enumerate(rgb))
        gzip_jsonl(EXPORT/'provenance'/(scene+'.rgb_hashes.jsonl.gz'),rows)

def make_static():
    for dirname in ['features','geometry','traces','goals','plans','provenance']:
        (EXPORT/dirname).mkdir(exist_ok=True,parents=True)
    shutil.copyfile(HERE/'reproduce.py',EXPORT/'reproduce.py')
    metadata=dict(checkpoint_round=2500,history_frames=1,checkpoint_sha256=read(HERE.parent/'freeze.json')['model_sha256'],
                  vision_weight_sha256=frozen_hash(Path(read(ROOT/'experiments/four_room_single/config.json')['vision_weights'])),rooms={})
    for scene in SCENES:
        old=OLD[scene];card_path=HERE/(scene+'.graph.npz')
        cal=read(EVAL/(old+'.calibration.json'))
        with np.load(card_path) as g:
            np.savez_compressed(EXPORT/'geometry'/(scene+'.npz'),poses=g['poses'],transitions=g['transitions'],
                                cardinal_m=cardinal_distance(scene,{'cardinal':card_path}))
        np.savez_compressed(EXPORT/'features'/(scene+'.npz'),features=np.load(HERE/(scene+'.features.npy')),
                    reference_features=np.load(EVAL/(old+'.reference_features.npy')),references=np.array(cal['references']),cutoff=cal['threshold'])
        capture=read(HERE/(scene+'.capture.json'))
        write(EXPORT/'provenance'/(scene+'.capture.json'),capture)
        field_source=(THOR/'locobot_vector_rooms_15' if scene=='FloorPlan202' else HERE)/(scene+'.field.npz')
        survey=field_source.with_name(scene+'.survey.npz')
        with np.load(survey) as geometry:
            meta=dict(survey_cells=len(geometry['indices']),survey_spacing_m=float(geometry['spacing']),
                      surveyed_edges=int(geometry['native_edges']) if 'native_edges' in geometry else None,
                      adjacent_edges=int(geometry['adjacent_edges']) if 'adjacent_edges' in geometry else None)
        metadata['rooms'][scene]=dict(reference_room=old,calibration=cal,features_sha256=frozen_hash(HERE/(scene+'.features.npy')),
             graph_sha256=frozen_hash(card_path),native_field_sha256=frozen_hash(field_source),survey_sha256=frozen_hash(survey),**meta)
        with np.load(field_source) as geom:
            np.savez_compressed(EXPORT/'geometry'/(scene+'.field.npz'),**{k:geom[k] for k in ('boundary','vertices','graph','origin','spacing')})
        for arm in ('cardinal','fullnative'):
            jobs=read(HERE/(scene+'.'+arm+'.jobs.json'))
            gzip_jsonl(EXPORT/'plans'/(scene+'.'+arm+'.jsonl.gz'),jobs)
        job_ids=sorted({r['goal'] for r in jobs})
        # Native previews are rendered after inference to avoid affecting the registered jobs.
        # The exact model inputs are the saved gallery features.
        gzip_jsonl(EXPORT/'traces'/(scene+'.cardinal.jsonl.gz'),lines(HERE/(scene+'.cardinal.jsonl')))
    write(EXPORT/'provenance'/'features.json',metadata)

def export_previews(scene,ids):
    gd=EXPORT/'goals'/scene
    gd.mkdir(exist_ok=True)
    with gzip.open(EXPORT/'provenance'/(scene+'.rgb_hashes.jsonl.gz'),'rt',encoding='utf8') as fp:
        originals={r['goal']:r['sha256'] for r in map(json.loads,fp)}
    receipt=[]
    for g in ids:
        source=HERE/'previews'/scene/(str(g)+'.png')
        if not source.exists():continue
        image=np.asarray(Image.open(source).convert('RGB'))
        digest=hashlib.sha256(image.tobytes()).hexdigest()
        receipt.append(dict(goal=g,gallery_rgb_sha256=originals[g],preview_rgb_sha256=digest,
                            identical=digest==originals[g]))
        shutil.copy(source,gd/source.name)
    write(EXPORT/'provenance'/(scene+'.previews.json'),receipt)

def make_native():
    completed={}
    old_needed={}
    for scene in SCENES:
        plan=read(HERE/(scene+'.fullnative.jobs.json'))
        export_previews(scene,sorted({j['goal'] for j in plan}))
        rows=list(lines(HERE/(scene+'.fullnative.jsonl')))
        key=lambda j:(j['arm'],j['goal'],j['trial'],j['seed'],j['start'],j['heading'])
        assert len(plan)==len(rows) and set(map(key,plan))==set(map(key,rows)),(scene,len(rows),len(plan))
        gzip_jsonl(EXPORT/'traces'/(scene+'.native.jsonl.gz'),sorted(rows,key=key))
        for r in plan:
            if 'old_goal' in r:
                old_needed.setdefault(r['reference_room'],set()).add((r['old_goal'],r['old_trial']))
    return old_needed

def make_baseline(old_needed):
    matches=[]
    for old,keys in old_needed.items():
        base=EVAL/(old+'.native.actor.jsonl')
        rows=[j for j in lines(base) if j['experiment']=='heldout' and (j['goal'],j['trial']) in keys]
        assert len(rows)==len(keys),(old,len(keys),len(rows))
        assert all(not r['possible_overlap'] for r in rows)
        matches.extend(rows)
    gzip_jsonl(EXPORT/'traces'/'familiar_matched.jsonl.gz',matches)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['static','native','pixels','all']);args=parser.parse_args()
    if args.step in ('all','static'):make_static()
    if args.step in ('all','pixels'):pixel_hashes()
    if args.step in ('all','native'):make_baseline(make_native())
