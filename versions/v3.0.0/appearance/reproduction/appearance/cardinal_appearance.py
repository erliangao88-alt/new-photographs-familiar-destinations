from pathlib import Path
import os, sys, json, gzip, time, hashlib
import numpy as np
import torch
H=Path(__file__).resolve().parent
E=H.parent/'evaluation'
GALLERY=Path(os.getenv('VUSFA_ALBEDO_GALLERY',H))
sys.path.insert(0,str(E))
from grid_engine import load_model,rollout
from prepare import ROOT,read
from register import cardinal_distance
from vusfa.vision import FrozenResNet50
@torch.inference_mode()
def condition(vision, model, scene):
    cfg=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms'][scene]
    record=read(H/(scene+'.original.json'))
    a=record['goal24'];known=np.array(read(E/(scene+'.calibration.json'))['references'])
    p=np.load(Path(cfg['anchors'])/(scene+'.poses.npy'))
    nodes=np.r_[np.arange(0,len(p),6),known[known%6!=0]]
    inv={x:i for i,x in enumerate(nodes)}
    with np.load(cfg['cardinal']) as v:graph=v['transitions']
    tr=np.zeros((len(nodes),4),int);tr[:len(graph)]=graph;tr[len(graph):]=np.arange(len(graph),len(nodes))[:,None]
    dist=cardinal_distance(scene,cfg)
    near=lambda l,r:dist[nodes[l]//24,nodes[r]//24]
    jobs=[j for j in read(E/(scene+'.cardinal.jobs.json')) if j['goal']==a and j['experiment']=='known']
    assert len(jobs)==50 and len(known) in (4,5) and a in known
    orig=np.load(GALLERY/(scene+'.original.rgb.npy'),mmap_mode='r')
    archived=np.load(Path(cfg['anchors'])/(scene+'.rgb.npy'),mmap_mode='r')[::6]
    visual={}
    sq={}
    def stats(images,base):
        ae=[];frac=[]
        for l in range(0,len(images),16):
            delta=np.abs(images[l:l+16].astype('int16')-base[l:l+16])
            ae.extend(delta.mean(axis=(1,2,3)).tolist());frac.extend((delta>8).mean(axis=(1,2,3)).tolist())
        return {'mae':float(np.mean(ae)),'max_mae':max(ae),'max_fraction_channel_error_over_8':max(frac),'views_mae_over_0p5':int((np.array(ae)>.5).sum()),'goal_mae':ae[inv[a]]}
    visual['native_original_to_archive']=stats(orig,archived)
    assert visual['native_original_to_archive']['max_mae']<.5
    for c in ['original','target','background']:
        ims=np.load(GALLERY/(scene+'.'+c+'.rgb.npy'),mmap_mode='r')
        assert hashlib.sha256(ims.tobytes()).hexdigest()==read(H/(scene+'.'+c+'.json'))['rgb_sha256']
        visual[c]=stats(ims,orig)
        vec=np.zeros((len(nodes),2048),dtype=np.float32)
        for i in range(0,len(ims),24):
            vec[i:min(i+24,len(ims))]=vision(np.array(ims[i:i+24])).cpu().numpy()
        sq[c]=vec
        visual[c]['goal_rgb_sha256']=hashlib.sha256(ims[inv[a]].tobytes()).hexdigest()
        visual[c]['gallery_rgb_sha256']=read(H/(scene+'.'+c+'.json'))['rgb_sha256']
        visual[c]['goal_to_original_cosine']=float(np.dot(sq[c][inv[a]],sq['original'][inv[a]])/(np.linalg.norm(sq[c][inv[a]])*np.linalg.norm(sq['original'][inv[a]])))
    fn=H/(scene+'.cardinal.episodes.jsonl.gz')
    with gzip.open(fn.with_suffix('.tmp'),'wt',encoding='utf8') as out:
        for c in ['original','target','background','stale']:
            world='target' if c=='stale' else c
            photo='original' if c=='stale' else c
            trials=[dict(**{**j,'goal':inv[j['goal']],'start':inv[j['start']],'experiment':'appearance'},condition=c) for j in jobs]
            rows=rollout(model,sq[world],p[nodes],tr,trials,near,goal_features=sq[photo],known=[inv[x] for x in known])
            for j,r in zip(jobs,rows):
                r.update(goal=a,start=j['start'],state_ids=nodes[r['state_ids']].tolist(),final_train_zone_ids=nodes[r['final_train_zone_ids']].tolist())
                out.write(json.dumps(r,separators=(',',':'))+'\n')
    fn.with_suffix('.tmp').replace(fn)
    (H/(scene+'.visual.json')).write_text(json.dumps(visual,indent=2))
    print(scene,len(rows)*4,'done',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False
    vis=FrozenResNet50(ROOT/'assets/vision/candidate_keras_v02_notop.h5',device='cuda')
    model=load_model()
    for scene in ['FloorPlan1','FloorPlan401','FloorPlan301','FloorPlan201']:
        if (H/(scene+'.cardinal.episodes.jsonl.gz')).exists():continue
        while not (H/(scene+'.background.json')).exists():time.sleep(4)
        condition(vis, model,scene)

