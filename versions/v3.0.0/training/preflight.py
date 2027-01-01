"""Check packaged training sources, a frozen policy and optional native resources."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--assets',action='store_true',help='Check external files, worker imports and room geometry')
    ap.add_argument('--render',action='store_true',help='Also request one fresh RGB frame per verified room')
    args=ap.parse_args()
    sys.dont_write_bytecode=True
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    spec=read(HERE/'provenance/external_assets.json')
    staged=HERE/'runtime_paths.json'
    paths=read(staged) if staged.exists() else spec['defaults']
    thor=Path(os.environ.get('VUSFA_THOR_ROOT',paths['thor'])).resolve()
    os.environ['VUSFA_THOR_ROOT']=str(thor)
    sources=read(HERE/'provenance/source_files.json')
    overrides={'experiments/four_room/config.json':'local_parent_sha256',
               'experiments/four_room_single/config.json':'local_config_sha256',
               'experiments/four_room_single/assets/catalog.json':'local_catalog_sha256'}
    for rel,s in sources.items():
        expected=paths[overrides[rel]] if staged.exists() and rel in overrides else s['sha256']
        if sha(HERE/rel)!=expected:raise ValueError(f'Changed package input: {rel}')
    import numpy as np
    import torch
    from experiments.four_room_single import train
    from experiments.four_room.parallel_collection import FourWayCollectors
    from experiments.four_room.routes import MultiRoutes
    from experiments.four_room.environment import make_room
    from experiments.four_room_single.single_frame import SingleFrameVUSFA
    assert Path(train.__file__).resolve().is_relative_to(HERE)
    config=read(HERE/'experiments/four_room_single/config.json')
    catalog=HERE/'experiments/four_room_single/assets/catalog.json'
    config['catalog_sha256']=sha(catalog)
    with train.experiment():
        train.validate(config)
    for scene,details in read(catalog)['rooms'].items():
        file=catalog.parent/(scene+'.distances.npy')
        assert details['distance_sha256']==sha(file)
        distances=np.load(file,allow_pickle=False)
        assert distances.shape==(details['position_count'],5) and np.isfinite(distances).all()
    assert read(HERE/'provenance/config.json')==dict(config,
        vision_weights=spec['defaults']['vision'],
        catalog_sha256=sources['experiments/four_room_single/assets/catalog.json']['sha256'])
    if sha(args.model)!=spec['model_sha256']:raise ValueError('Unexpected frozen model SHA-256')
    policy=torch.load(args.model,mmap=True,weights_only=True,map_location='cpu')
    assert policy['round']==2500 and policy['config']['history_frames']==1
    m=SingleFrameVUSFA(policy['config']).requires_grad_(False).eval()
    m.load_state_dict(policy['model'],strict=True)
    torch.set_num_threads(2)
    with torch.inference_mode():
        x=torch.zeros(1,1,2048)
        z=m.paired_logits(x,x)
        assert z.shape==(1,5) and torch.isfinite(z).all()
        branch=m(x,x,epsilon=torch.zeros(1,512))
        assert torch.equal(branch["logits"],z)
        assert branch["psi"].shape==branch["omega"].shape==(1,512)
        assert torch.isfinite(branch["value"]).all()
        assert torch.equal(branch["value"],(branch["psi"]*branch["omega"]).sum(-1))
    report=dict(source_files=len(sources),checkpoint_round=policy['round'],model_sha256=spec['model_sha256'],
                trainable_architecture_parameters=sum(p.numel() for p in m.parameters()),logits_shape=list(z.shape),
                configured_rooms=config['scenes'],configured_goals=20,cuda_available=torch.cuda.is_available())
    if args.assets or args.render:
        roots=dict(thor=thor,window=Path(paths['window']),vision=Path(paths['vision']))
        for r in spec['files']:
            p=roots[r['root']] if r['path']=='.' else roots[r['root']]/r['path']
            if not p.is_file() or p.stat().st_size!=r['bytes'] or sha(p)!=r['sha256']:
                raise ValueError(f'External resource mismatch: {p}')
        worker=thor/'.venv/Scripts/python.exe'
        probe='from vusfa.env.nativebridge.thor_windows import SOURCE, WindowsController; import ai2thor.controller; print(WindowsController.__name__, ai2thor.controller.__file__)'
        subprocess.run([str(worker),'-B','-c',probe],cwd=HERE,check=True,stdout=sys.stderr)
        report['verified_external_files']=len(spec['files'])
        report['room_anchors']={}
        for scene in config['scenes']:
            with train.experiment():
                room=make_room(dict(config,lanes_per_room=5),device='cpu',scene=scene)
            try:
                row={'positions':len(room._anchors)//24,'goals':len(room.goal_pose_indices)}
                if args.render:
                    first=room._goals[0]
                    pose,frames=room.service.render_many(room._anchors[[first]])
                    delta=np.abs(frames[0].astype(np.int16)-room._images[first])
                    assert np.allclose(pose[0],room._anchors[first],atol=.001)
                    assert delta.mean()<=.5 and (delta.max(2)>8).mean()<=.005
                    row.update(rgb_mae=float(delta.mean()),fraction_pixels_with_channel_delta_over_8=float((delta.max(2)>8).mean()))
                report['room_anchors'][scene]=row
            finally:room.close()
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
