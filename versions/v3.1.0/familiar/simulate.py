"""Native 15 degree held-out mean sweeps. Do not change v3 trajectories or plans."""
import argparse,sys,time,json,os,pathlib,hashlib,contextlib
from pathlib import Path
here=Path(__file__).resolve().parent
SCENES=['FloorPlan1','FloorPlan201','FloorPlan301','FloorPlan401']
def read(f): return json.loads(f.read_bytes())
def batches(data,scene,batch):
    plan=read(data/f'{scene}.expanded.jobs.json')
    assert len(plan)==[6670,10390,4160,5360][SCENES.index(scene)]
    assert batch%10==0
    for ix in range(0,len(plan),batch):
        yield f'{scene}_{ix:05d}',plan[ix:ix+batch]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='v3 native simulation scratch directory with visual arrays')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--batch',type=int,default=480)
    p.add_argument('--worker',required=True)
    p.add_argument('--scenes',nargs='+',default=SCENES)
    p.add_argument('--cache-dir',type=Path)
    opt=p.parse_args()
    opt.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(opt.data.resolve()))
    from native_eval import evaluate,load_model,ROOT,FrozenResNet50,torch
    from vusfa.env.fine_native import NativeFineService
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    model=load_model()
    vis=FrozenResNet50(read(ROOT/'experiments/four_room_single/config.json')['vision_weights'],device='cuda')
    cat=read(ROOT/'experiments/four_room_single/assets/catalog.json')['rooms']
    for scene in opt.scenes:
        cal=read(opt.data/f'{scene}.calibration.json')
        assert scene in SCENES and len(cal['references'])==(4 if scene=='FloorPlan201' else 5)
        assert scene!='FloorPlan201' or 3372 not in cal['references']
        with contextlib.ExitStack() as ctx:
            if opt.cache_dir:
                from exact_cache import exact
                cache=ctx.enter_context(exact(opt.cache_dir,scene))
            ctx.enter_context(contextlib.closing(NativeFineService(scene)))
            for stem,jobs in batches(opt.data,scene,opt.batch):
                dest=opt.out/(stem+'.jsonl')
                lock=dest.with_suffix('.lock')
                if dest.is_file():continue
                try:
                    with lock.open('x') as f:f.write(json.dumps({'worker':opt.worker,'pid':os.getpid(),'start':time.time()}))
                except FileExistsError:continue
                try:
                    if dest.is_file():continue
                    tmp=dest.with_suffix('.pending')
                    key=lambda r:(r['scene'],r['goal'],r['trial'],r['start'],r['seed'])
                    known={key(j) for j in jobs}
                    remain=jobs
                    if tmp.exists():
                        lines=tmp.read_bytes().splitlines(keepends=True)
                        if lines and not lines[-1].endswith(b'\n'):tmp.write_bytes(b''.join(lines[:-1]));lines.pop()
                        done={key(json.loads(l)) for l in lines}
                        assert done<=known and len(done)==len(lines)
                        remain=[j for j in jobs if key(j) not in done]
                    print(time.strftime('%H:%M:%S'),opt.worker,'START',stem,len(remain),flush=True)
                    t=time.monotonic()
                    with tmp.open('a',encoding='utf8') as f:
                        if remain:evaluate(model,vis,scene,cat[scene],remain,'mean',f)
                        f.flush();os.fsync(f.fileno())
                    rows=list(map(json.loads,tmp.read_bytes().splitlines()))
                    assert len(known)==len(rows) and {key(r) for r in rows}==known
                    assert all(r['experiment']=='heldout' and r['goal'] not in cat[scene]['goal_pose_indices'] and r['method']=='mean' for r in rows)
                    tmp.replace(dest)
                    print(time.strftime('%H:%M:%S'),opt.worker,'DONE',stem,len(rows),sum(r['steps'] for r in rows),'decisions',sum(r['success'] for r in rows),'stops',round(time.monotonic()-t,1),'s',flush=True)
                    if opt.cache_dir:print('cache',cache,flush=True)
                finally:
                    lock.unlink(missing_ok=True)
                if (opt.out/('retire_'+opt.worker)).exists():return
if __name__=='__main__':main()
