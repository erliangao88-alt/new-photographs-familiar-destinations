"""Independent exploratory check of the training forward pass on the same 640 arms as SF."""
import argparse
import torch
from native_eval import ROOT,HERE,read,load_model,FrozenResNet50,evaluate
from analyze import SCENES,readrows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scene',nargs='*',default=list(SCENES))
    opt=p.parse_args()
    torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False
    m=load_model()
    v=FrozenResNet50(read(ROOT/'experiments/four_room_single/config.json')['vision_weights'],device='cuda')
    rs=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms']
    for scene in opt.scene:
        jobs=[j for j in read(HERE/(scene+'.native.jobs.json')) if j['experiment']!='known']
        assert len(jobs)==160
        path=HERE/(scene+'.control.mean.jsonl')
        if path.exists():
            assert len(list(readrows(path)))==160
            continue
        with path.with_suffix('.pending').open('w',encoding='utf8') as stream:evaluate(m,v,scene,rs[scene],jobs,'mean',stream)
        path.with_suffix('.pending').replace(path)
