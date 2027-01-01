"""Check cached anchor visual encodings against the released CPU ResNet implementation."""
import numpy as np
import torch
from pathlib import Path
from prepare import HERE,ROOT,read,write
from vusfa.vision import FrozenResNet50
@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cfg=read(ROOT/'experiments/four_room_single/config.json')
    model=FrozenResNet50(cfg['vision_weights'])
    out={}
    for sc,rec in read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms'].items():
        file=Path(rec['anchors'])/(sc+'.rgb.npy')
        rgb=np.load(file,mmap_mode='r')
        refs=read(HERE/(sc+'.calibration.json'))['references']
        rng=np.random.default_rng(int(sc[9:])+123)
        ids=np.unique(np.r_[refs,rng.choice(len(rgb),size=20,replace=False)])
        features=np.load(HERE/(sc+'.features.npy'),mmap_mode='r')[ids]
        fresh=np.concatenate([model(rgb[ids[i:i+8]]).numpy() for i in range(0,len(ids),8)])
        diff=np.abs(fresh-features)
        cos=np.sum(fresh.astype(float)*features,axis=1)/(np.linalg.norm(fresh.astype(float),axis=1)*np.linalg.norm(features.astype(float),axis=1))
        out[sc]=dict(n=len(ids),max_abs=float(diff.max()),mean_abs=float(diff.mean()),min_cosine=float(cos.min()))
        assert cos.min()>.99999
    write(HERE/'visual_feature_qa.json',out)
if __name__=='__main__':main()
