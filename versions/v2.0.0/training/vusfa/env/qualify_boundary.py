"""Build FloorPlan1's refined field in staging and publish only after native-fixture qualification."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import shapely

from .fine_distance_field import CollisionField, prepare_polygon, verify_distance_fields
from .paths import ANCHOR_ROOT, ASSET_ROOT
from .protocol import sha256


SCENE = 'FloorPlan1'


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def evaluate(field, starts, ends, actions, blocked, goals):
    walked=np.linalg.norm((ends-starts)[:,[0,2]],axis=1)
    before,after=[],[]
    for goal in goals:
        target=np.tile(goal,(len(starts),1))
        before.append(field.many(starts,target))
        after.append(field.many(ends,target))
    d1,d2=np.array(before).T,np.array(after).T
    eu=np.linalg.norm(ends[:,None,[0,2]]-goals[None,:,[0,2]],axis=-1)
    residual=np.abs(d1-d2)-walked[:,None]
    if (not np.isfinite([d1,d2]).all() or min(d1.min(),d2.min())<0 or
            not np.allclose(walked[(actions<2)&~blocked],.25,atol=.001)):
        raise ValueError('Invalid distances or native free step.')
    stats=dict(transitions=len(starts),free=int(((actions<2)&~blocked).sum()),blocked=int(blocked.sum()),
               turns=int((actions>=2).sum()),all_goal_checks=int(d1.size),
               max_step_excess_m=float(residual.max(initial=0.)),
               max_euclid_excess_m=float((eu-d2).max(initial=0.)),
               turn_block_max_change_m=float(np.abs(d1-d2)[blocked|(actions>=2)].max(initial=0.)),
               crossing_count=int(np.count_nonzero((d1<=1.)!=(d2<=1.))))
    if max(stats[k] for k in ('max_step_excess_m','max_euclid_excess_m','turn_block_max_change_m'))>.002:
        at=np.unravel_index(residual.argmax(),residual.shape)
        raise ValueError(f'Native qualification failed {stats}, worst {at}: {starts[at[0]]}->{ends[at[0]]}')
    return stats,d1,d2


def build(boundary,fixture,sight,staging):
    anchor=ANCHOR_ROOT
    def item(suffix): return anchor/(SCENE+suffix)
    for suffix in ('.json','.survey.npz','.barriers.json'):
        shutil.copyfile(item(suffix),staging/item(suffix).name)
    receipt=staging/(SCENE+'.boundary.npz')
    shutil.copyfile(boundary,receipt)
    meta=json.loads(item('.json').read_bytes())
    audit=json.loads((anchor/'distance_audit.json').read_bytes())
    record=audit['rooms'][SCENE]
    if sha256(fixture)!=record['fixture_sha256']:
        raise ValueError('The original independent native movement fixture has changed.')
    manifest=json.loads((anchor/'distance_manifest.json').read_bytes())
    with np.load(item('.survey.npz')) as survey:
        ids=survey['indices'];origin=survey['origin'][[0,2]];spacing=float(survey['spacing'])
    with np.load(receipt) as b:
        if int(b['schema'])!=1 or str(b['scene'])!=SCENE or str(b['anchor_sha256'])!=sha256(item('.json')):
            raise ValueError('Refinement was captured with a different Player/layout.')
        points,tri,edges,clear=b['points'],b['triangles'],b['edges'],b['edge_clear']
        stable=b['stable'];incident=b['incident']
        native_edges={tuple(e) for e,c in zip(edges,clear,strict=True) if c.all()}
        for a,b1,c in tri:
            if not stable[[a,b1,c]].all() or any(tuple(sorted(edge)) not in native_edges for edge in ((a,b1),(b1,c),(c,a))):
                raise ValueError('A refinement face lacks native edge or landing evidence.')
        holdout={k:b[k] for k in ('starts','ends','actions','blocked')}
    barrier=json.loads(item('.barriers.json').read_bytes())
    field=CollisionField.construct(ids,origin,spacing,barrier['barriers'],(points,tri))
    legacy=prepare_polygon(ids,barrier['barriers'])
    incident_index=shapely.Point((incident-origin)/spacing)
    old_offset=float(legacy.distance(incident_index)*spacing)
    new_coverage=field.poly.difference(legacy)
    rejected=shapely.points((points[~stable]-origin)/spacing)
    if shapely.covers(new_coverage,rejected).any():
        raise ValueError('The added boundary contains a native-rejected landing.')
    if not field.poly.covers(shapely.Point((incident-origin)/spacing)):
        raise ValueError('The confirmed incident landing must lie inside the new measured domain.')
    anchors=np.load(item('.poses.npy'),mmap_mode='r')
    goal_ids=np.asarray(meta['goal_pose_indices'])
    goals=anchors[goal_ids]
    starts=anchors[::24]
    meters=np.column_stack([field.many(starts,np.tile(g,(len(starts),1))) for g in goals])
    with np.load(ASSET_ROOT/'cardinal'/(SCENE+'.npz')) as card:
        edges=card['transitions'][:,0].reshape(len(starts),4)//4
    max_card=float(np.abs(meters[edges,:]-meters[:,None,:]).max())
    if max_card>.252 or not np.isfinite(meters).all() or not np.allclose(meters[goal_ids//24,np.arange(5)],0):
        raise ValueError('Invalid native anchor or cardinal lookup')
    field_file=staging/(SCENE+'.field.npz')
    np.savez_compressed(field_file,schema=2,vertices=field.vertices,graph=field.graph,
        boundary=np.frombuffer(shapely.to_wkb(field.poly),dtype='u1'),origin=origin,spacing=spacing,
        player=json.dumps(meta['player_sha256'],sort_keys=True),pose_sha256=meta['pose_sha256'],
        survey_sha256=sha256(item('.survey.npz')),barriers_sha256=sha256(item('.barriers.json')),
        boundary_sha256=sha256(receipt))
    dist_file=staging/(SCENE+'.distances.npz')
    np.savez_compressed(dist_file,schema=2,distances_m=meters,goal_pose_indices=goal_ids,
        poses_sha256=meta['pose_sha256'],field_sha256=sha256(field_file),survey_sha256=sha256(item('.survey.npz')),
        max_native_cardinal_delta_m=max_card)
    local,d1,d2=evaluate(field,**holdout,goals=goals)
    at=np.linalg.norm(holdout['ends'][:,[0,2]]-incident,axis=1)<1e-5
    ingress=int(np.count_nonzero(at & (holdout['actions']<2) & ~holdout['blocked']))
    local.update(native_ingress=ingress,stable_landings=int(stable.sum()),rejected_landings=int((~stable).sum()),
                 certified_edges=len(native_edges),certified_faces=len(tri),boundary_sha256=sha256(receipt),
                 incident_xz_m=incident.tolist(),incident_covered=True,previous_offset_m=old_offset,
                 added_area_m2=float(new_coverage.area*spacing**2),rejected_landings_added=0)
    if not ingress or not local['free'] or not local['blocked'] or not local['turns']:
        raise ValueError('Targeted native acceptance did not include ingress, egress, rotations and blocked moves.')
    local['pass']=True
    with np.load(fixture) as f:
        orig,d1,d2=evaluate(field,f['starts'],f['ends'],f['actions'],f['blocked'],goals)
        g=f['goal_ids']; ix=np.arange(len(g)); t1=d1[ix,g]; t2=d2[ix,g]
        walk=np.linalg.norm((f['ends']-f['starts'])[:,[0,2]],axis=1)
        eu=np.linalg.norm((f['ends']-goals[g])[:,[0,2]],axis=1)
        err=abs(t1-t2)-walk
        i=int(err.argmax())
        record.update(obstacle_detours_over_25cm=int((t2>eu+.25).sum()),range_crossings_1m=int(((t1<=1)!=(t2<=1)).sum()),
                      dist_shorter_than_euclid=int((t2<eu-.002).sum()),maximum_step_bound_excess_m=float(err.max()),exceed_2mm=int((err>.002).sum()),
                      worst=dict(src=f['starts'][i].tolist(),dst=f['ends'][i].tolist(),goal=int(g[i]),before=float(t1[i]),after=float(t2[i])))
    with np.load(sight) as f:
        direct=f['direct_m']; clear=f['clear']
        ds=field.many(f['starts'],f['goals'][f['goal_ids']])
        excess=abs(ds-direct)[clear]
        if excess.max()>.002 or min(clear.sum(),(~clear).sum())<1: raise ValueError('Native capsule line-of-sight check failed')
        record.update(clear_capsule_segments=int(clear.sum()),blocked_capsule_segments=int((~clear).sum()),
                      max_distance_excess_on_clear_m=float(excess.max()),error_quantiles_on_clear_m=np.quantile(excess,[.5,.9,.95,.99,1]).tolist(),
                      blocked_los_detours_over_25cm=int(((~clear)&(ds>direct+.25)).sum()),sight_fixture_sha256=sha256(sight))
    record.update(field_sha256=sha256(field_file),distance_field_sha256=sha256(dist_file),local_boundary=local,
                  all_goal_max_step_bound_excess_m=orig['max_step_excess_m'],all_goal_max_euclid_bound_excess_m=orig['max_euclid_excess_m'],
                  all_goal_checks=orig['all_goal_checks'],all_goal_exceedances_2mm=0,turn_or_block_max_distance_change=orig['turn_block_max_change_m'],
                  free_translations=orig['free'],blocked_translations=orig['blocked'],rotations=orig['turns'],transitions=orig['transitions'])
    manifest['scenes'][SCENE].update(field=sha256(field_file),distances=sha256(dist_file),boundary=sha256(receipt))
    write_json(staging/'distance_audit.json',audit)
    write_json(staging/'distance_manifest.json',manifest)
    verify_distance_fields([SCENE],staging)
    print(json.dumps(dict(original=orig,local=local,cardinal_max_delta=max_card)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('boundary','fixture','sight'): p.add_argument(name,type=Path)
    p.add_argument('--publish',action='store_true')
    args=p.parse_args()
    with tempfile.TemporaryDirectory(dir=ANCHOR_ROOT) as tmp:
        folder=Path(tmp)
        build(args.boundary,args.fixture,args.sight,folder)
        if args.publish:
            for name in (SCENE+'.boundary.npz',SCENE+'.field.npz',SCENE+'.distances.npz','distance_audit.json','distance_manifest.json'):
                os.replace(folder/name,ANCHOR_ROOT/name)
            verify_distance_fields([SCENE])
