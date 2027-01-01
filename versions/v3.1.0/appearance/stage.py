"""Prepare a fresh mean-code rollout tree based on the released V3 material intervention."""
from pathlib import Path
import argparse
import json
import shutil
import hashlib

ROOT=Path(__file__).resolve().parent
def stage(base,out):
    receipt=json.loads((ROOT/'manifest.json').read_bytes())
    if out.exists():
        raise FileExistsError('Choose a new directory to avoid mixing old and new rollouts.')
    files=receipt['baseline_files']
    for f,expected in files.items():
        if not f.startswith('reproduction/'):
            continue
        src=base/f
        buf=src.read_bytes()
        if f.endswith(('.py','.csv','.json','.ps1','.cs','.md')):
            buf=buf.replace(b'\r\n',b'\n')
        assert hashlib.sha256(buf).hexdigest()==expected,f
        dest=out/Path(f).relative_to('reproduction')
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dest)
    for f in ['appearance/native_eval_appearance.py','evaluation/grid_engine.py']:
        shutil.copyfile(ROOT/'reproduction'/f,out/f)
    print('Mean-code reproduction tree:',out.resolve())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,default=ROOT.parents[1]/'v3.0.0'/'appearance')
    parser.add_argument('--output',type=Path,default=ROOT/'rollout_tree')
    args=parser.parse_args()
    stage(args.baseline,args.output)

