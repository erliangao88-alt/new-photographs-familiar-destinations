"""Check navigation videos, action/pose records and their evaluation provenance."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as fp:
        return hashlib.file_digest(fp,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def angle(x):
    return (x+180.)%360.-180.


def decode(path,ffmpeg):
    cmd=[ffmpeg,'-nostdin','-v','error','-xerror','-threads','1','-i',str(path),
         '-map','0:v:0','-f','null','-','-progress','pipe:1','-nostats']
    report=subprocess.run(cmd,check=True,capture_output=True).stdout.decode('utf8')
    counts=[int(x.split('=')[1]) for x in report.splitlines() if x.startswith('frame=')]
    return counts[-1]


def audit_rows(path,scene):
    raw=path/f"{scene}.native.actor.jsonl"
    if raw.exists():
        data=raw.read_bytes()
    else:
        data=gzip.decompress(raw.with_suffix('.jsonl.gz').read_bytes())
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def check_audit(rows,row,poses,actions,dist):
    # Compare the original action, coordinate and geodesic series.
    matches=[e for e in rows if e['experiment']=='known' and e['goal']==row['goal_node'] and e['trial']==row['trial']]
    assert len(matches)==1
    e=matches[0]
    assert e['scene']==row['scene'] and e['seed']==row['seed'] and e['start']==row['start_node']
    assert e['success'] and e['stop'] and e['actions']==actions.tolist()
    np.testing.assert_allclose(e['poses_xzyaw'],poses[:,[0,2,3]],rtol=0.,atol=.001)
    np.testing.assert_allclose(e['distances_m'],dist,rtol=0.,atol=.002)


def main():
    if not __debug__:
        raise RuntimeError('Use a Python interpreter without -O. Verification needs assertions.')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ffmpeg',help='FFmpeg executable for full-stream decoding')
    ap.add_argument('--training',type=Path,help='Training source root, for independent collision-field distance checks')
    ap.add_argument('--evaluation',type=Path,help='Directory containing native per-room actor JSONL or JSONL.GZ files')
    ap.add_argument('--output',type=Path,help='Also save the verification summary here')
    a=ap.parse_args()
    fields={}
    if a.training:
        sys.path.insert(0,str(a.training.resolve()))
        import shapely
        from vusfa.env.fine_distance_field import CollisionField
        for path in sorted((ROOT/'geometry').glob('*.field.npz')):
            with np.load(path,allow_pickle=False) as v:
                fields[path.name.split('.')[0]]=CollisionField(shapely.from_wkb(v['boundary'].tobytes()),
                    v['vertices'],v['graph'],v['origin'],float(v['spacing']))
        assert len(fields)==4
    clips=read(ROOT/'clips.json')
    freeze=read(ROOT/'recorder/freeze.json')
    assert freeze['history_frames']==1 and freeze['round']==2500
    ids=freeze['evaluation_reference_indices']
    assert len(ids)==len(set(ids))==19 and [r['goal_index'] for r in clips]==ids
    assert len(list((ROOT/'movies').glob('*.mp4')))==len(clips)
    assert len(list((ROOT/'reference').glob('*.png')))==len(clips)
    assert len(list((ROOT/'tracking').glob('*.npz')))==len(clips)
    with (ROOT/'index.csv').open(encoding='utf-8-sig',newline='') as f:
        index=list(csv.DictReader(f))
    assert len(index)==len(clips)
    demos=[json.loads(s) for s in (ROOT/'recorder/supplemental_attempts.jsonl').read_bytes().splitlines()]
    assert all(x['goal_index'] in ids and x['model_sha256']==freeze['model_sha256'] for x in demos)
    assert len(demos)==len({(x['goal_index'],x['seed'],x['start_node']) for x in demos})
    if a.evaluation:
        audit={scene:audit_rows(a.evaluation,scene) for scene in {x['scene'] for x in clips}}
        audited={(e['scene'],e['goal'],e['start'],e['seed']) for rows in audit.values() for e in rows}
        assert not any((x['scene'],x['goal_node'],x['start_node'],x['seed']) in audited for x in demos)
    steps=translated=matched=hits=0
    max_error=0.
    for row,entry in zip(clips,index):
        for key,value in entry.items():
            assert value==str(row[key])
        assert row['model_sha256']==freeze['model_sha256'] and row['checkpoint_round']==freeze['round']
        assert row['encoder_sha256']==sha(ROOT/'recorder/encode.py')
        assert row['terminal']=='successful_STOP'
        assert row['max_camera_mae']<12 and row['max_reference_mae']<12
        assert row['resolution']==[1024,704] and row['fps']==4
        assert row['coded_frames']==row['frames']+6 and row['coded_frames']==row['duration_s']*row['fps']
        movie=ROOT/row['movie']
        tracking=ROOT/row['tracking']
        assert movie.stat().st_size==row['bytes'] and sha(movie)==row['file_sha256']
        assert sha(tracking)==row['tracking_sha256'] and sha(ROOT/row['reference'])==row['reference_sha256']
        if a.ffmpeg:
            assert decode(movie,a.ffmpeg)==row['coded_frames']
        anchors=ROOT/'geometry'/(row['scene']+'.starts.npz')
        with np.load(tracking,allow_pickle=False) as t,np.load(anchors,allow_pickle=False) as base:
            p=t['poses'].astype(float); acts=t['actions'].astype(int)
            goal=t['goal_pose'].astype(float); d=t['distance_m']
            assert p.shape==(len(acts)+1,4) and goal.shape==(4,) and d.shape==(len(p),)
            assert len(acts)==row['steps'] and 1<len(acts)<=500 and len(p)==row['frames']
            assert acts[-1]==4 and np.logical_and(acts[:-1]>=0,acts[:-1]<4).all()
            assert np.array_equal(p[-2],p[-1]) and np.max(np.abs(np.diff(p[:,1])))<.001
            np.testing.assert_allclose([p[0],p[-1],goal],[row['start_pose'],row['stop_pose'],row['goal_pose']],rtol=0.,atol=.0001)
            start,goal_id=row['start_node'],row['goal_node']
            assert start==t['node_ids'][0]
            np.testing.assert_allclose([p[0],goal],base['poses'][[start,goal_id]],rtol=0.,atol=.0001)
            col,=np.flatnonzero(base['goal_nodes']==goal_id)
            tab=base['distances'][:,col]
            assert abs(tab[start//24]-d[0])<.001
            maximum=float(tab.max())
            assert abs(maximum-row['maximum_standard_distance_m'])<.001
            assert d[0]>=3. if maximum>=3. else d[0]>=maximum-.15
            delta=np.diff(p[:,[0,2]],axis=0)
            rotation=angle(np.diff(p[:,3]))
            np.testing.assert_allclose(rotation,np.select([acts==2,acts==3],[-15.,15.],0.),rtol=0.,atol=.05)
            distance=np.linalg.norm(delta,axis=1)
            moved=distance>.001
            assert np.all((~moved)|(acts<2)) and moved.sum()==row['translations'] and moved.any()
            yaw=np.deg2rad(p[:-1,3])
            desired=.25*np.column_stack((np.sin(yaw),np.cos(yaw)))*np.where(acts==1,-1,1)[:,None]
            np.testing.assert_allclose(delta[moved],desired[moved],rtol=0.,atol=.001)
            heading=np.abs(angle(p[:,3]-goal[3]))
            np.testing.assert_allclose(heading,t['heading_error_deg'],rtol=0.,atol=.001)
            zone=(d<=1.)&(heading<25.)
            assert zone[-1] and np.flatnonzero(zone)[0]==row['first_arrival']
            np.testing.assert_allclose([d[0],d[-1],heading[-1],distance.sum()],
                [row['start_distance_m'],row['end_distance_m'],row['end_heading_error_deg'],row['walked_m']],rtol=0.,atol=.001)
            direct=np.linalg.norm(p[:,[0,2]]-goal[[0,2]],axis=1)
            assert (d>=direct-.002).all() and abs(direct[0]-row['start_euclidean_m'])<.001
            assert row['source'] in ('registered','supplemental')
            if row['source']=='registered':
                if a.evaluation:
                    check_audit(audit[row['scene']],row,p,acts,d)
                    matched+=1
            else:
                m=[x for x in demos if x['goal_index']==row['goal_index'] and x['seed']==row['seed'] and x['start_node']==start]
                assert len(m)==1 and all(row[k]==v for k,v in m[0].items())
                hits+=1
            if fields:
                estimate=fields[row['scene']].many(p,np.broadcast_to(goal,p.shape))
                error=float(np.max(np.abs(estimate-d)))
                assert error<.002
                max_error=max(max_error,error)
            steps+=len(acts);translated+=int(moved.sum())
    report=dict(clips=len(clips),sources=dict(Counter(c['source'] for c in clips)),
                successful_active_stops=len(clips),actions=steps,successful_translations=translated,
                starts_at_least_3_5_m=sum(c['start_distance_m']>=3.5 for c in clips),
                starts_at_least_3_m=sum(c['start_distance_m']>=3 for c in clips),
                longest_standard_start_below_3_m=sum(c['maximum_standard_distance_m']<3 for c in clips),
                decoded_movies=len(clips) if a.ffmpeg else 0,
                recomputed_routes=len(clips) if fields else 0,
                matched_audit_trajectories=matched,matched_extra_trajectories=hits,
                extra_completed_attempts=len(demos),max_encoded_camera_mae=max(c['max_camera_mae'] for c in clips),
                max_encoded_target_mae=max(c['max_reference_mae'] for c in clips))
    if fields:
        report['max_recomputed_geodesic_error_m']=max_error
    output=json.dumps(report,indent=2)
    print(output)
    if a.output:
        a.output.write_text(output+'\n',encoding='utf8')


if __name__=='__main__':
    main()
