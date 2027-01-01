"""Replay a staged v3.0.0 unseen protocol with state and goal posterior means.

Place this file beside run_unseen.py in a new v3.0.0 registered workspace.
Both protocols retain every registered start, instruction and action quantile.
"""
import argparse
import json
import time
import torch
from prepare_unseen import HERE,ROOT,SCENES,read
from grid_engine import StochasticGate,load_model
from run_unseen import cardinal,native,FrozenResNet50

sampled_action = StochasticGate.act
def mean_action(self,mu,sd,goals,mask,lanes):
    # The action generator is a separate stream and is left untouched.
    self.gsd.zero_()
    return sampled_action(self,mu,torch.zeros_like(sd),goals,mask,lanes)

class MarkMethod:
    def __init__(self,stream):
        self.stream=stream
    def write(self,line):
        assert line.count('"method":"actor"')==1
        self.stream.write(line.replace('"method":"actor"','"method":"mean"',1))
    def flush(self):
        self.stream.flush()

def key(j):
    return (j.get("arm","cardinal"),j["goal"],j["trial"])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('protocol',choices=['fullnative','cardinal'])
    ap.add_argument('scenes',nargs='*')
    opt=ap.parse_args()
    StochasticGate.act=mean_action
    torch.set_num_threads(2)
    model=load_model()
    vision=None
    if opt.protocol=='fullnative':
        torch.backends.cudnn.allow_tf32=False
        vision=FrozenResNet50(read(ROOT/'experiments/four_room_single/config.json')['vision_weights'],device='cuda')
    for scene in opt.scenes or SCENES:
        assert scene in SCENES
        jobfile=HERE/(scene+'.'+opt.protocol+'.jobs.json')
        plan=read(jobfile)
        queue={key(j):j for j in plan}
        assert len(queue)==len(plan)
        out=HERE/(scene+'.'+opt.protocol+'.mean.jsonl')
        if out.exists():
            for r in map(json.loads,out.open(encoding='utf8')):
                j=queue.pop(key(r))
                assert r['method']=='mean' and all(r[k]==v for k,v in j.items())
        print(time.strftime('%H:%M:%S'),scene,'remaining',len(queue),flush=True)
        if queue:
            with out.open('a',encoding='utf8') as f:
                stream=MarkMethod(f)
                if vision is None:cardinal(model,scene,list(queue.values()),stream)
                else:native(model,vision,scene,list(queue.values()),stream)
        print(time.strftime('%H:%M:%S'),scene,'complete',opt.protocol,'MB CUDA',round(torch.cuda.max_memory_allocated()/1e6,1),flush=True)
