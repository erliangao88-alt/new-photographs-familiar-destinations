"""Pack each complete expansion in plan order; never include pending runs."""
import gzip, json, argparse, hashlib
from pathlib import Path
from simulate import SCENES,batches

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--chunks',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch',type=int,default=480)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    info={}
    for sc in SCENES:
        name=sc+'.expanded.mean.jsonl.gz'
        dest=a.output/name
        n=0
        with dest.with_suffix('.partial').open('wb') as stream,gzip.GzipFile(filename='',fileobj=stream,mode='wb',compresslevel=6,mtime=0) as z:
            for stem,jobs in batches(a.data,sc,a.batch):
                key=lambda j:(j['scene'],j['goal'],j['trial'],j['start'],j['seed'])
                lines=(a.chunks/(stem+'.jsonl')).read_bytes().splitlines()
                r={key(json.loads(line)):line for line in lines}
                assert len(jobs)==len(r)==len(lines)
                for job in jobs:z.write(r[key(job)]+b'\n')
                n+=len(r)
        dest.with_suffix('.partial').replace(dest)
        info[name]=dict(trials=n,bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        print(name,n,dest.stat().st_size)
    assert sum(i['trials'] for i in info.values())==26580
    (a.output/'trace_inventory.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
