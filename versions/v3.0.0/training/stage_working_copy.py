"""Create a fresh runnable tree with local asset paths and untouched Python sources."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def stage(dest,thor,window,vision):
    if dest.exists() or dest.is_relative_to(HERE):
        raise SystemExit('Choose a new working directory outside the source package.')
    manifest=read(HERE/'provenance/source_files.json')
    for name,spec in manifest.items():
        if sha(HERE/name)!=spec['sha256']:raise ValueError(f'Original source digest mismatch: {name}')
    for p in [thor/'builds/ithor_locobot_v2/AI2THOR.exe',thor/'pdusf/locobot_vector_rooms_15/distance_manifest.json',
              window/'anchors/distance_manifest.json',vision]:
        if not p.is_file():raise FileNotFoundError(p)
    shutil.copytree(HERE,dest,ignore=shutil.ignore_patterns('__pycache__','*.pyc','runs','logs'))
    cat=dest/'experiments/four_room_single/assets/catalog.json'
    cfg=dest/'experiments/four_room_single/config.json'
    parent=dest/'experiments/four_room/config.json'
    data,config=read(cat),read(cfg)
    for scene,rec in data['rooms'].items():
        kitchen=scene=='FloorPlan1'
        rec['anchors']=str((window/'anchors') if kitchen else (thor/'pdusf/locobot_vector_rooms_15'))
        rec['cardinal']=str(((window/'cardinal') if kitchen else (thor/'pdusf/locobot_vector_rooms'))/(scene+'.npz'))
    config['vision_weights']=str(vision)
    baseline=read(parent)
    baseline['vision_weights']=str(vision)
    if read(parent)!=baseline:write(parent,baseline)
    if read(cat)!=data:write(cat,data)
    if read(cfg)!=config:write(cfg,config)
    write(dest/'runtime_paths.json',dict(thor=str(thor),window=str(window),vision=str(vision),
        local_catalog_sha256=sha(cat),local_config_sha256=sha(cfg),local_parent_sha256=sha(parent)))
    print(dest)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('dest','thor','window','vision'):ap.add_argument('--'+arg,type=Path,required=True)
    args=ap.parse_args()
    stage(*(getattr(args,k).expanduser().resolve() for k in ('dest','thor','window','vision')))
