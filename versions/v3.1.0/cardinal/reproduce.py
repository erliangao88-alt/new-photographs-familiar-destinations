"""Replay both paired cardinal conditions and calculate design-matched contrasts.

NumPy and Python 3.11+. Use a standard Python invocation without -O.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

SCENES = ('FloorPlan1', 'FloorPlan201', 'FloorPlan301', 'FloorPlan401')
FOLDER = Path(__file__).resolve().parent
RADII = ((1., '1m'), (.5, '0p5m'), (.25, '0p25m'))
MODES = ('sampled', 'mean')
N_BOOT = 4000
SEED = 19591204


def write_csv(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        columns = dict.fromkeys(k for row in rows for k in row)
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def yaw(a, b):
    return np.abs((a-b+180)%360-180)


def check(row, job, mode, geometry):
    """Recompute the movement mask, transition sequence, hit and STOP events."""
    assert row['method'] == mode and all(row[k] == v for k, v in job.items())
    p, t, d, refs = geometry
    g = job['goal']
    path = np.asarray(row['state_ids'], int)
    acts = np.asarray(row['actions'], int)
    n = len(acts)
    assert n == row['steps'] == len(path)-1 and 0 < n <= 500
    assert 0 <= acts.min() and acts.max() <= 4 and 4 not in acts[:-1]
    assert path[0] == job['start'] and np.all(path % 6 == 0)
    assert path.min() >= 0 and path.max() < len(p)
    stopped = bool(acts[-1] == 4)
    assert row['stop'] == stopped and row['timeout'] != stopped and (stopped or n == 500)
    expected = np.where(acts == 4, path[:-1], 6*t[path[:-1]//6, np.minimum(acts, 3)])
    assert np.array_equal(expected, path[1:])
    blocked = set()
    for a, before, after in zip(acts, path[:-1], path[1:]):
        assert a not in blocked
        if a < 2 and after == before:
            blocked.add(a)
        else:
            blocked.clear()
    ds = d[path//24, g//24]
    angle = yaw(p[path, 3], p[g, 3])
    assert ds[0] >= 1 and not (ds[0] <= 1 and angle[0] < 25)
    assert np.array_equal(p[path[-1]], row['final_pose'])
    assert row['start_distance_m'] == ds[0] and row['final_distance_m'] == ds[-1]
    assert row['final_angle_deg'] == angle[-1]
    for radius, k in RADII:
        hits = (ds <= radius) & (angle < 25)
        first = np.flatnonzero(hits)
        assert row['reach_'+k] == bool(len(first))
        assert row['success_'+k] == bool(stopped and hits[-1])
        assert row['first_hit_'+k] == (int(first[0]) if len(first) else None)
    assert row['success'] == row['success_1m'] and row['entered_stop_zone'] == row['reach_1m']
    old_dist = d[path[-1]//24, refs//24]
    old = (old_dist <= 1) & (yaw(p[path[-1], 3], p[refs, 3]) < 25)
    assert np.array_equal(row['final_train_distances_m'], old_dist)
    assert sorted(row['final_train_zone_ids']) == sorted(refs[old].tolist())
    if job['experiment'] == 'swap':
        other = job['cross_goal']
        cross = d[path[-1]//24, other//24] <= 1 and yaw(p[path[-1], 3], p[other, 3]) < 25
        assert row['cross_stop'] == bool(stopped and cross)
    assert not (row['success'] and old.any() and not job['possible_overlap'])
    reach, success = row['reach_1m'], row['success']
    return dict(steps=n, arrival=reach, correct_stop=success, wrong_stop=stopped and not success,
                timeout=not stopped, success_also_old=success and bool(old.any()),
                wrong_stop_old=stopped and not success and bool(old.any()),
                pass_old=reach and not success and stopped and bool(old.any()),
                pass_outside=reach and not success and stopped and not bool(old.any()),
                pass_timeout=reach and not stopped, cross_stop=row.get('cross_stop', False),
                arrival_05=row['reach_0p5m'], correct_stop_05=row['success_0p5m'],
                arrival_025=row['reach_0p25m'], correct_stop_025=row['success_0p25m'])


def possible(job, radius):
    return any(dist <= 2*radius+1e-4 and angle <= 50.0001
               for dist, angle in zip(job['old_distance_m'], job['old_angle']))


def geometry_support(geometry, goals):
    """Identify every eligible heading and joint destination pose by enumeration."""
    poses, _, d, refs = geometry
    cards = np.arange(0,len(poses),6)
    old_d = d[cards[:,None]//24,refs[None,:]//24]
    old_match = yaw(poses[cards,None,3],poses[None,refs,3]) < 25
    old = {r: ((old_d<=r) & old_match).any(axis=1) for r,_ in RADII}
    data = {}
    for goal in goals:
        diff = yaw(poses[cards,3], poses[goal,3])
        dist = d[cards//24, goal//24]
        data[goal] = dict(eligible=bool(((diff<25) & (dist<=1)).any()),
                          exact_shared={r:bool(((diff<25) & (dist<=r) & old[r]).any())
                                        for r,_ in RADII})
    return data


def replay(v3, data):
    ev = v3/'evaluation'
    recorded = load(data/'inference_audit.json')
    manifest = load(ev/'familiar_coverage_manifest.json')
    assert manifest['checkpoint_sha256'] == recorded['checkpoint_sha256']
    assert manifest['evaluated_training_references'] == 19 and manifest['round'] == 2500
    rows = []
    for scene in SCENES:
        print('Verifying', scene, flush=True)
        files = [scene+x for x in ('.geometry.npz', '.cardinal.jobs.json', '.cardinal.actor.jsonl.gz')]
        for name in files:
            assert manifest['sha256'][name] == sha(ev/name)
        with np.load(ev/files[0]) as geo:
            arrays = [geo[k] for k in ('poses','cardinal_transitions','cardinal_cell_distances_m','references')]
        p, _, _, refs = arrays
        jobs = load(ev/files[1])
        support = geometry_support(arrays, {j['goal'] for j in jobs})
        assert len(jobs) == recorded['rooms'][scene]['n']
        keys = set()
        paired = defaultdict(list)
        with gzip.open(ev/files[2], 'rt', encoding='utf8') as a, \
                gzip.open(data/(scene+'.cardinal.mean.jsonl.gz'), 'rt', encoding='utf8') as b:
            for job, la, lb in zip(jobs, a, b, strict=True):
                key = (job['experiment'], job['goal'], job['trial'])
                assert key not in keys and job['scene'] == scene and job['protocol'] == 'cardinal'
                keys.add(key)
                assert (job['goal'] in refs) == (job['group'] == 'known')
                assert possible(job, 1.) == job['possible_overlap']
                s, m = json.loads(la), json.loads(lb)
                assert la.endswith('\n') and lb.endswith('\n')
                record = dict(job,
                              sampled=check(s, job, 'actor', arrays),
                              mean=check(m, job, 'mean', arrays),
                              first_action_same=s['actions'][0] == m['actions'][0],
                              full_sequence_same=s['actions'] == m['actions'],
                              **support[job['goal']])
                if not record['eligible']:
                    assert (scene, job['experiment'], job['goal']) == ('FloorPlan301','known',1624)
                rows.append(record)
                if job['experiment'] == 'swap':
                    paired[job['pair'], job['trial']].append((record, s, m))
        assert len(paired) == 40
        for (u, su, mu), (v, sv, mv) in paired.values():
            assert u['goal'] == v['cross_goal'] and v['goal'] == u['cross_goal']
            assert u['start'] == v['start'] and u['seed'] == v['seed']
            assert not u['possible_overlap'] and not v['possible_overlap']
            assert u['nearest_training'] != v['nearest_training']
            for own, other, source in ((u,v,(su,mu)),(v,u,(sv,mv))):
                for mode, arm in zip(MODES, source):
                    ids = arm['final_train_zone_ids'] if arm['stop'] else []
                    own[mode]['supplied_old'] = own['nearest_training'] in ids
                    own[mode]['alternate_old'] = other['nearest_training'] in ids
    return rows


def aggregate(rows):
    n = len(rows)
    out = dict(trials=n, first_action_same=sum(r['first_action_same'] for r in rows),
               full_sequence_same=sum(r['full_sequence_same'] for r in rows))
    for mode in MODES:
        for k in rows[0][mode]:
            out[mode+'_'+k] = sum(r[mode][k] for r in rows)
        assert out[mode+'_correct_stop']+out[mode+'_wrong_stop']+out[mode+'_timeout'] == n
        assert sum(out[mode+'_'+k] for k in ('correct_stop','pass_old','pass_outside','pass_timeout')) == out[mode+'_arrival']
    for k in ('arrival','correct_stop'):
        both = sum(r['sampled'][k] and r['mean'][k] for r in rows)
        out[k+'_both'] = both
        out[k+'_sampled_only'] = out['sampled_'+k]-both
        out[k+'_mean_only'] = out['mean_'+k]-both
        out[k+'_neither'] = n-out['sampled_'+k]-out['mean_'+k]+both
        out[k+'_delta_pp'] = 100*(out['mean_'+k]-out['sampled_'+k])/n
    return out


def contrasts(records, exact=False):
    """Joint goal bootstrap with shared indices for both encodings."""
    for (r, _), suffix in zip(RADII, ('','_05','_025')):
        for zone in (('exact_disjoint','exact_shared') if exact else ('all','disjoint','possible')):
            rng = np.random.default_rng(SEED)
            grouped = defaultdict(lambda: defaultdict(list))
            for j in records:
                shared = j['exact_shared'][r] if exact else possible(j,r)
                if zone != 'all' and shared != (zone in ('possible','exact_shared')):
                    continue
                grouped[j['scene'],j['group']][j['goal']].append(
                    [j[m][metric+suffix] for metric in ('arrival','correct_stop') for m in MODES])
            cells = {}
            for scene in SCENES:
                for group in ('low','high'):
                    cell = grouped[scene, group]
                    if not cell:
                        continue
                    assert all(len(chunk)==10 for chunk in cell.values())
                    vals = np.asarray([np.mean(q,axis=0) for _,q in sorted(cell.items())])
                    ids = rng.integers(len(vals),size=(N_BOOT,len(vals)))
                    cells[scene,group] = len(vals), np.vstack([vals.mean(0), vals[ids].mean(1)])
            keep = [sc for sc in SCENES if (sc,'low') in cells and (sc,'high') in cells]
            if not keep:
                continue
            for weighting in ('room_equal','pooled'):
                by = {}
                ns = {}
                for group in ('low','high'):
                    counts, outcomes = zip(*(cells[sc,group] for sc in keep))
                    by[group] = 100*np.average(outcomes,axis=0,weights=counts if weighting=='pooled' else None)
                    ns[group] = 10*sum(counts)
                for idx, measure in enumerate(('arrival','correct_stop')):
                    result = dict(radius_m=r,zone=zone,weight=weighting,measure=measure,
                                  rooms=len(keep),low_trials=ns['low'],high_trials=ns['high'])
                    gaps = []
                    for offset, mode in enumerate(MODES):
                        i = 2*idx+offset
                        for group in ('low','high'):
                            result[mode+'_'+group+'_pct'] = by[group][0,i]
                        gaps.append(by['high'][:,i]-by['low'][:,i])
                    for label, diff in zip(('sampled','mean','interaction'),gaps+[gaps[1]-gaps[0]]):
                        result[label+'_pp'] = diff[0]
                        result[label+'_ci_low'], result[label+'_ci_high'] = np.quantile(diff[1:], [.025,.975])
                    yield result


def interval(v):
    return dict(estimate_pp=float(v[0]),ci95_pp=np.quantile(v[1:],[.025,.975]).tolist())


def specificity(rows):
    """Same-start paired swap, preserving both explanations in each cluster."""
    rng = np.random.default_rng(25001204)
    draws = []
    for room in SCENES:
        by_pair = defaultdict(list)
        for r in rows:
            if r['scene']==room and r['experiment']=='swap':
                by_pair[r['pair']].append([int(r[m]['supplied_old'])-int(r[m]['alternate_old'])
                                           for m in MODES])
        assert len(by_pair)==4 and all(len(g)==20 for g in by_pair.values())
        data = np.asarray([np.mean(g,axis=0) for _,g in sorted(by_pair.items())])
        ids = rng.integers(4,size=(10000,4))
        draws.append(np.vstack([data.mean(0),data[ids].mean(1)]))
    s, m = (100*np.mean(draws,axis=0)).T
    return dict(pair_draws=10000,seed=25001204,sampled=interval(s),mean=interval(m),
                mean_minus_sampled=interval(m-s))


def encoding_effects(rows):
    """Pooled paired changes in outcome, stratified by room and goal type."""
    for label in ('known','eligible_known','heldout','disjoint','possible','exact_disjoint','exact_shared'):
        rng = np.random.default_rng(SEED)
        groups = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if label.startswith('eligible') and not r['eligible']:
                continue
            if r['experiment'] != ('known' if label.endswith('known') else 'heldout'):
                continue
            if label in ('disjoint','possible') and r['possible_overlap'] != (label=='possible'):
                continue
            if label.startswith('exact_') and r['exact_shared'][1.] != (label=='exact_shared'):
                continue
            groups[r['scene'],r['group']][r['goal']].append(
                [int(r['mean'][k])-int(r['sampled'][k]) for k in ('arrival','correct_stop','timeout')])
        draws, counts = [], []
        for _, cell in sorted(groups.items()):
            vals = np.asarray([np.mean(q,axis=0) for _,q in sorted(cell.items())])
            ids = rng.integers(len(vals),size=(N_BOOT,len(vals)))
            draws.append(np.vstack([vals.mean(0), vals[ids].mean(1)]))
            counts.append(len(vals))
        diff = 100*np.average(draws,axis=0,weights=counts)
        for event, v in zip(('arrival','correct_stop','timeout'), diff.T):
            lo, hi = np.quantile(v[1:],[.025,.975])
            yield dict(panel=label,event=event,goals=sum(counts),mean_minus_sampled_pp=v[0],
                       ci_low=lo,ci_high=hi)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v3',type=Path,default=FOLDER.parent.parent/'v3.0.0')
    parser.add_argument('--data',type=Path,default=FOLDER)
    parser.add_argument('--out',type=Path,default=Path('cardinal-checks'))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Verification requires assertions. Run Python without -O.')
    rows = replay(args.v3,args.data)
    summary = dict(n=len(rows), paired=True, resamples=N_BOOT, seed=SEED, panels={})
    detail = []
    heldout = [j for j in rows if j['experiment'] == 'heldout']
    for label, count in [('known',950), ('heldout',26900), ('swap',320), ('eligible_known',900)]:
        panel = [j for j in rows if (j['experiment']==label or
                 (label=='eligible_known' and j['experiment']=='known' and j['eligible']))]
        assert len(panel) == count
        summary['panels'][label] = aggregate(panel)
        for sc in ('all',)+SCENES:
            for group in (('all',) if label.endswith('known') else ('all','high','low')):
                for zone in (('all','possible','disjoint','exact_shared','exact_disjoint') if label=='heldout' else ('all',)):
                    selected = [j for j in panel if (sc=='all' or j['scene']==sc)
                                and (group=='all' or j['group']==group)
                                and (zone=='all' or (j['exact_shared'][1.] if zone.startswith('exact_') else
                                     j['possible_overlap'])==(zone in ('possible','exact_shared')))]
                    if selected:
                        detail.append(dict(panel=label,room=sc,similarity=group,zone=zone,**aggregate(selected)))
    assert len(rows)==28170 and len({(j['scene'],j['goal']) for j in heldout}) == 2690
    args.out.mkdir(parents=True,exist_ok=True)
    write_csv(args.out/'outcomes.csv', detail)
    write_csv(args.out/'contrasts.csv', list(contrasts(heldout)))
    write_csv(args.out/'exact_graph_contrasts.csv', list(contrasts(heldout, exact=True)))
    write_csv(args.out/'encoding_effects.csv', list(encoding_effects(rows)))
    summary['swap_old_reference_specificity'] = specificity(rows)
    (args.out/'paired_cardinal.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary))


if __name__ == '__main__':
    run()
