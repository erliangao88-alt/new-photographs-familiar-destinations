"""Validate CPU reference policy, acceleration and the geometry shipped for re-scoring."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from prepare import HERE,ROOT,positions,read,write
from register import cardinal_distance
from grid_engine import StochasticGate,load_model
sys.path.insert(0,str(HERE.parents[1]/'github_release_1665/repo/evaluation'))
from paper_policy import PaperPolicy
@torch.inference_mode()
def main():
    cpu=load_model(device='cpu'); gpu=load_model(device='cuda')
    room_catalog=read(ROOT/'experiments/four_room/assets/catalog.json')['rooms']
    rng=np.random.default_rng(1204); audits={}
    for scene,rec in room_catalog.items():
        feat=np.load(HERE/(scene+'.features.npy'),mmap_mode='r')
        p=positions(scene,rec)
        refs=read(HERE/(scene+'.calibration.json'))['references']
        with np.load(rec['cardinal']) as card:trans=card['transitions'].copy()
        np.savez_compressed(HERE/(scene+'.geometry.npz'),poses=p,cardinal_transitions=trans,
                            cardinal_cell_distances_m=cardinal_distance(scene,rec).astype('float32'),
                            native_anchor_distances_m=np.load(HERE/(scene+'.distances.npy')),references=np.array(refs))
        m=512
        h=rng.integers(0,len(feat),size=(m,4))
        seeds=rng.integers(0,2**32,size=m)
        unique=np.asarray(refs);gid=rng.integers(len(refs),size=m)
        mask=rng.random((m,5))>.1;mask[:,4]=True
        goals=torch.from_numpy(feat[unique]); history=torch.from_numpy(feat[h])
        paper=PaperPolicy(cpu,goals[:,None].expand(-1,4,-1),seeds)
        original,_=paper.act(history,torch.tensor(gid),torch.tensor(mask),np.arange(m))
        gate=StochasticGate(gpu,goals.cuda(),seeds)
        f=torch.as_tensor(np.array(feat),device='cuda')
        weights=gpu.encoder[0].weight.view(512,4,2048)
        parts=torch.stack([F.linear(f,weights[:,i,:]) for i in range(4)])
        hidden=(parts[torch.arange(4,device='cuda'),torch.as_tensor(h,device='cuda')].sum(dim=-2)+gpu.encoder[0].bias).relu()
        mu,sd=gpu.encoder[2](hidden).chunk(2,dim=-1)
        direct=gpu.encode(history.cuda())
        raw=gate.act(mu,sd,torch.as_tensor(gid,device='cuda'),mask,np.arange(m))
        mismatch=int((raw!=original.numpy()).sum())
        err=float(torch.stack([(u-v).abs().max() for u,v in zip((mu,sd),direct)]).max().cpu())
        audits[scene]=dict(samples=m,sampled_action_mismatch=mismatch,max_encoder_abs_difference=err)
        assert mismatch==0 and err<.0002
    write(HERE/'stochastic_policy_qa.json',audits)
if __name__=='__main__':
    torch.set_num_threads(2);main()
