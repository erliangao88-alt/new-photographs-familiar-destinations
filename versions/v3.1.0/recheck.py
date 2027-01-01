"""Rescore the paired v3.1.0 study on CPU. Python 3.11+ and NumPy."""
from pathlib import Path
import argparse,os,subprocess,sys,hashlib,json,csv,math
HERE=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def same(x,y):
    if x==y:return True
    if isinstance(x,dict) and isinstance(y,dict):return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
    if isinstance(x,list) and isinstance(y,list):return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
    try:
        return math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1e-7)
    except (ValueError,TypeError):return False
def check(f,g):
    if sha(f)==sha(g):return
    if f.suffix=='.json':
        assert same(json.loads(f.read_bytes()),json.loads(g.read_bytes())),f.name
    else:
        assert f.suffix=='.csv'
        from itertools import zip_longest
        with f.open(encoding='utf-8-sig',newline='') as a,g.open(encoding='utf-8-sig',newline='') as b:
            for i,(x,y) in enumerate(zip_longest(csv.reader(a),csv.reader(b))):
                assert x is not None and y is not None and same(x,y),(f.name,i)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True,help='New directory for recomputed tables and execution logs')
    ap.add_argument('--v3',type=Path,default=HERE.parent/'v3.0.0')
    opt=ap.parse_args()
    b=opt.v3.resolve()
    z=json.loads((b/'freeze.json').read_bytes())
    assert z['round']==2500 and z['model_sha256']=='9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e'
    out=opt.out.resolve();out.mkdir(parents=True,exist_ok=False)
    jobs=[('familiar','analyze.py',['--baseline',b/'evaluation','--out'],'checks'),
          ('cardinal','reproduce.py',['--v3',b,'--out'],'checks'),
          ('appearance','reanalyze.py',['--baseline',b/'appearance','--output'],'tables'),
          ('unseen','reproduce.py',['--baseline',b/'unseen','--output'],'checks')]
    for panel,script,flags,folder in jobs:
        d=HERE/panel;o=out/panel
        print('Checking',panel,flush=True)
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
        env.pop('PYTHONOPTIMIZE',None)
        with (out/(panel+'.log')).open('wb') as log:
            subprocess.run([sys.executable,'-B',d/script,*flags,o],env=env,cwd=d,stdout=log,check=True)
            if panel=='familiar':
                subprocess.run([sys.executable,'-B',d/'hubs.py','--baseline',b/'evaluation','--out',o],env=env,cwd=d,stdout=log,check=True)
                assert (o/'landmark_edges.csv').exists() and (o/'landmark_degrees.csv').exists()
        files=sorted(f for f in o.iterdir() if f.suffix in ['.json','.csv'])
        assert len(files)>=2
        for f in files:check(f,d/folder/f.name)
        print('  Matched',len(files),'tables and summaries.',flush=True)
    d=json.loads((out/'familiar/summary.json').read_bytes())
    for k in ['known','heldout','swap']:
        for m in ['sampled','mean']:
            c=d[k][m];print(k,m,c['n'],c['arrive_1m'],c['correct_1m'],c['timeout'])
    print('All four panels reproduced. See the per-panel logs for details.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not run with -O')
    main()
