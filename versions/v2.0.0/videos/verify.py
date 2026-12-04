"""Verify released movies, route geometry, native action semantics and recording exceptions."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def angle(d):return (d+180.)%360.-180.

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ffmpeg',help='Also decode every movie using this FFmpeg executable')
    ap.add_argument('--training',type=Path,help='Use this study training package and Shapely/SciPy to independently recompute walkable distances')
    a=ap.parse_args()
    fields={}
    if a.training:
        sys.path.insert(0,str(a.training.resolve()))
        import shapely
        from vusfa.env.fine_distance_field import CollisionField
        for p in (ROOT/'geometry').glob('*.field.npz'):
            with np.load(p,allow_pickle=False) as v:
                fields[p.name.split('.')[0]]=CollisionField(shapely.from_wkb(v['boundary'].tobytes()),v['vertices'],v['graph'],v['origin'],float(v['spacing']))
        assert len(fields)==4
    rows=read(ROOT/'clips.json')
    assert len(rows)==len({r['goal_index'] for r in rows})==len(list((ROOT/'movies').glob('*.mp4')))==17
    translations=steps=0; max_error=0.
    for r in rows:
        movie=ROOT/r['movie']; track=ROOT/r['tracking']
        assert sha(movie)==r['file_sha256'] and movie.stat().st_size==r['bytes']
        assert sha(track)==r['tracking_sha256'] and sha(ROOT/r['reference'])==r['reference_sha256']
        with np.load(track,allow_pickle=False) as f:
            p=f['poses'].astype(float); acts=f['actions'].astype(int); goal=f['goal_pose']; d=f['distance_m']
            assert len(acts)==r['steps'] and len(p)==len(acts)+1==len(d) and acts[-1]==4 and (acts[:-1]<4).all()
            assert np.allclose([p[0],p[-1],goal],[r['start_pose'],r['stop_pose'],r['goal_pose']],atol=1e-5)
            delta=np.diff(p[:,[0,2]],axis=0); dist=np.linalg.norm(delta,axis=1)
            rotation=angle(np.diff(p[:,3]));assert np.allclose(rotation,np.select([acts==2,acts==3],[-15.,15.],0.),atol=.05)
            moved=dist>.001;assert np.all((~moved)|(acts<2)) and np.allclose(dist[moved],.25,atol=.001)
            headings=np.deg2rad(p[:-1,3]);directions=np.column_stack((np.sin(headings),np.cos(headings)))
            expected=.25*directions*np.where(acts==1,-1,1)[:,None]
            assert np.allclose(delta[moved],expected[moved],atol=.001)
            assert np.max(np.abs(np.diff(p[:,1])))<.001 and np.array_equal(p[-2],p[-1])
            bearing=np.abs(angle(p[:,3]-goal[3]))
            assert np.allclose(bearing,f['heading_error_deg'],atol=.001) and d[0]>=3. and d[-1]<=1. and bearing[-1]<=25
            assert np.allclose([d[0],d[-1],bearing[-1],dist.sum()],[r['start_distance_m'],r['end_distance_m'],r['end_heading_error_deg'],r['walked_m']],atol=.001)
            straight=np.linalg.norm(p[:,[0,2]]-goal[[0,2]],axis=1)
            assert np.all(d>=straight-.002) and abs(straight[0]-r['start_euclidean_m'])<.001 and r['terminal']=='successful_STOP'
            if fields:
                independent=fields[r['scene']].many(p,np.broadcast_to(goal,p.shape))
                diff=float(np.abs(independent-d).max());assert diff<.002;max_error=max(diff,max_error)
            steps+=len(acts);translations+=int(moved.sum())
        if a.ffmpeg:
            cmd=[a.ffmpeg,'-v','error','-xerror','-nostdin','-threads','1','-i',str(movie),'-map','0:v:0','-f','null','-','-progress','pipe:1','-nostats']
            out=subprocess.run(cmd,capture_output=True,check=True).stdout.decode('utf8')
            counts=[int(line.split('=')[1]) for line in out.splitlines() if line.startswith('frame=')]
            assert counts[-1]==r['coded_frames']==r['frames']+6
    starts=read(ROOT/'recorder/start_candidates.json');fine=read(ROOT/'recorder/fine_grid_exceptions.json')
    assert starts['11']['maximum_geodesic_m']<3 and fine['11']['continuous_polygon_geodesic_upper_bound_m']<3
    assert starts['17']['maximum_geodesic_m']<3 and fine['17']['max_geo_on_centers_m']<3
    checks=[json.loads(line) for line in (ROOT/'recorder/attempts.jsonl').read_text().splitlines()]
    edge=[j for j in checks if j.get('goal_index')==17 and j['result']=='native_move_check']
    assert all(j['distance_m']>3 and j['max_move_m']==0 and not j['unblocked_yaws'] and j['tested_yaws']==list(range(0,360,15)) for j in edge)
    attempts=sum(len(j['tested_yaws']) for j in edge)
    distinct=len({tuple(j['requested']) for j in edge})
    assert attempts==1056 and len(edge)==44 and distinct==43
    measured=dict(clips=len(rows),actions=steps,successful_translations=translations,native_boundary_tests=attempts,
                  distinct_boundary_positions=distinct,decoded_movies=len(rows) if a.ffmpeg else 0,independently_scored_movies=len(rows) if fields else 0)
    if fields:measured['max_recomputed_geodesic_error_m']=max_error
    print(json.dumps(measured,indent=2))

if __name__=='__main__':main()
