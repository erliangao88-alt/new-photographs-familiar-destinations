"""Check both encodings against the same v3.0.0 jobs and rescore their paired trajectories."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from pack import ROOT, SCENES, DEFAULT, key, records
from summarize import MODES, save, summarize


RADII = [(1., '1m'), (.5, '0p5m'), (.25, '0p25m')]


def verify(base, paths):
    catalog = dict((p, h) for h, p in (x.split('  ', 1) for x in (base/'SHA256SUMS').read_text('utf8').splitlines()))
    for p in paths:
        b = (base / p).read_bytes()
        if p.endswith('.json'):
            lf = b.replace(b'\r\n', b'\n')
            assert catalog[p] in {hashlib.sha256(x).hexdigest() for x in (lf, lf.replace(b'\n', b'\r\n'))}, p
        else:
            assert hashlib.sha256(b).hexdigest() == catalog[p], p


def indexed(path, method, plans):
    out = {}
    for r in records(path):
        k = key(r)
        assert k not in out and r['method'] == method
        assert all(r[field] == value for field, value in plans[k].items())
        out[k] = r
    assert out.keys() == plans.keys()
    return out


def controls(base, data):
    tables = []
    for root, method in [(base, 'actor'), (data, 'mean')]:
        table = {}
        for r in records(root / 'traces/familiar_matched.jsonl.gz'):
            k = r['scene'], r['goal'], r['trial']
            assert k not in table and r['experiment'] == 'heldout' and not r['possible_overlap']
            assert r['method'] == method
            d = np.asarray(r['distances_m'])
            p = np.asarray(r['poses_xzyaw'])
            angles = np.abs((p[:, 2] - (r['goal'] % 24)*15 + 180) % 360 - 180)
            assert len(d) == len(p) == r['steps'] + 1
            assert abs((r['start'] % 24)*15 - p[0, 2]) < 1e-3
            check_actions(r, np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) < .001)
            check_scores(r, d, angles)
            table[k] = r
        tables.append(table)
    assert tables[0].keys() == tables[1].keys() and len(tables[0]) == 120
    for k, r in tables[0].items():
        other = tables[1][k]
        assert all(r[field] == other[field] for field in ['seed', 'start', 'group', 'similarity', 'nearest_training'])
        assert r['poses_xzyaw'][0] == other['poses_xzyaw'][0]
    return tables


def check_actions(r, stationary):
    a = np.array(r['actions'])
    assert 1 <= len(a) == r['steps'] <= 500 and int(a.min()) >= 0 and int(a.max()) <= 4
    assert (a[:-1] != 4).all() and (len(a) == 500 or a[-1] == 4)
    assert (a[-1] == 4) == r['stop'] and (a[-1] != 4) == r['timeout']
    # After a blocked translation, that direction stays masked until a
    # successful motion. At most two distinct translations can be blocked.
    blocked = np.flatnonzero((a < 2) & stationary)
    if len(blocked):
        j = blocked[blocked + 1 < len(a)]
        assert (a[j] != a[j + 1]).all()
        j = j[j + 2 < len(a)]
        both = j[(a[j + 1] < 2) & stationary[j + 1]]
        assert (a[both + 2] >= 2).all()


def check_scores(r, d, ang):
    assert len(d) == len(ang) == r['steps'] + 1
    assert abs(d[-1] - r['final_distance_m']) < .001 and abs(d[0] - r['start_distance_m']) < .001
    assert abs(ang[-1] - r['final_angle_deg']) < .05
    for radius, name in RADII:
        hit = (d <= radius) & (ang < 25)
        assert not hit[0] and hit.any() == r['reach_' + name]
        assert (r['stop'] and hit[-1]) == r['success_' + name]
        assert (int(hit.argmax()) if hit.any() else None) == r['first_hit_' + name]


def trace(r, p, trans, dist):
    a = np.array(r['actions'])
    g = r['goal']
    if r['protocol'] == 'cardinal':
        path = np.array(r['state_ids'])
        assert len(path) == len(a) + 1 and path[0] == r['start']
        assert np.array_equal(path[1:], np.where(a == 4, path[:-1], trans[path[:-1], np.minimum(a, 3)]))
        d = dist[path // 4, g // 4]
        pos = p[path][:, [0, 2, 3]]
    else:
        pos = np.array(r['poses_xzyaw'])
        d = np.array(r['distances_m'])
        assert np.allclose(pos[0], [*p[r['start'], [0, 2]], r['heading']], atol=1e-5)
        assert d[0] > 1.00001 and abs(d[0] - r['planned_distance_m']) < .001
        assert np.all(d >= np.linalg.norm(pos[:, :2] - p[g, [0, 2]], axis=1) - .002)
        assert np.allclose((np.diff(pos[:, 2]) + 180) % 360 - 180, (a == 3)*15 - (a == 2)*15, atol=.05)
    assert d[0] >= .99999
    lengths = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
    assert np.all(lengths[a >= 2] < .001)
    assert np.all((lengths < .001) | (abs(lengths - .25) < .001))
    assert abs(lengths.sum() - r['path_m']) < .001
    ang = np.abs((pos[:, 2] - p[g, 3] + 180) % 360 - 180)
    check_actions(r, lengths < .001)
    check_scores(r, d, ang)
    return dict(steps=r['steps'], reach=int(r['reach_1m']), correct_stop=int(r['success_1m']),
                timeout=int(r['timeout']), left=int(r['reach_1m'] and (d[-1] > 1. or ang[-1] >= 25)),
                position=int(d.min() <= 1.), first_hit=r['first_hit_1m'] if r['reach_1m'] else -1, path_m=float(r['path_m']))


def match(plan, policies, tables):
    r = plan
    k = (r['reference_room'], r['old_goal'], r['old_trial'])
    row = {f: r[f] for f in ('scene', 'group', 'goal', 'trial', 'start', 'heading', 'seed',
                             'reference_room', 'old_goal', 'old_trial', 'old_start')}
    for mode, new, table in zip(MODES, policies, tables):
        old = table[k]
        assert old['start'] == r['old_start'] and old['seed'] == r['seed']
        assert old['group'] == r['group'] and old['similarity'] == r['old_similarity']
        assert abs(old['start_distance_m'] - r['old_distance_m']) < .001
        for field, source in [('reach', 'reach_1m'), ('stop', 'success_1m'), ('timeout', 'timeout')]:
            row[mode + '_old_' + field] = int(old[source])
            row[mode + '_new_' + field] = int(new[source])
    row['cosine_gap'] = abs(r['similarity'] - r['old_similarity'])
    row['distance_gap_m'] = abs(new['start_distance_m'] - old['start_distance_m'])
    row['detour_gap'] = abs(r['detour'] - r['old_detour'])
    row['bearing_gap_deg'] = r['bearing_difference_deg']
    row['caliper'] = int(row['cosine_gap'] <= .03 and row['distance_gap_m'] <= .5 and
                         row['detour_gap'] <= .25 and row['bearing_gap_deg'] <= 45.)
    return row


def matched_counts(rows, out):
    assert len(rows) == 240 and sum(r['caliper'] for r in rows) == 125
    old = lambda r: (r['reference_room'], r['old_goal'], r['old_trial'])
    assert set(Counter(map(old, rows)).values()) == {2}
    assert len({(r['scene'], r['goal'], r['start'], r['heading']) for r in rows}) == 229
    summary = []
    for subset in ('all', 'caliper'):
        for group in ('all', 'high', 'low'):
            s = [r for r in rows if (subset == 'all' or r['caliper']) and (group == 'all' or r['group'] == group)]
            summary.append(dict(subset=subset, group=group, pairs=len(s), familiar_trials=len(set(map(old, s))),
                                distinct_new=len({(r['scene'], r['goal'], r['start'], r['heading']) for r in s}),
                                **{k: sum(r[k] for r in s) for k in rows[0] if k.startswith(('mean_', 'sampled_'))}))
    save(out / 'matched_pairs.csv', rows)
    save(out / 'matched_counts.csv', summary)


def main(opt):
    if not __debug__:
        raise RuntimeError('Verification requires Python without -O.')
    base, data, out = opt.baseline, opt.data, opt.output
    out.mkdir(parents=True, exist_ok=True)
    verify(base, ['provenance/features.json', 'traces/familiar_matched.jsonl.gz'])
    source = json.loads((base / 'provenance/features.json').read_text('utf8'))
    assert source['history_frames'] == 1 and source['checkpoint_round'] == 2500
    assert source['checkpoint_sha256'] == '9d06bfc86bcf3944509261fdd72e48090e39fd318957e81ec7c30328098f5a7e'
    assert source['vision_weight_sha256'] == '751baea102ae63f0990607883ff819cfe18276d5116605673c5ff7e42e34e945'
    pairs, matched, inventory = [], [], []
    rescored = Counter()
    tables = None if opt.protocol == 'cardinal' else controls(base, data)
    for scene in SCENES:
        verify(base, ['geometry/' + scene + '.npz', 'features/' + scene + '.npz'])
        with np.load(base / 'geometry' / (scene + '.npz')) as geo:
            p, trans, d = geo['poses'], geo['transitions'], geo['cardinal_m']
        with np.load(base / 'features' / (scene + '.npz')) as feat:
            refs, cutoff = feat['references'], float(feat['cutoff'])
            f, v = feat['features'].astype(float), feat['reference_features'].astype(float)
        cal = source['rooms'][scene]['calibration']
        assert np.array_equal(refs, cal['references']) and cutoff == cal['threshold']
        assert len(refs) == (4 if scene in ('FloorPlan202', 'FloorPlan203') else 5)
        cos = (f / np.linalg.norm(f, axis=1)[:, None]) @ (v / np.linalg.norm(v, axis=1)[:, None]).T
        similarity = cos.max(axis=1)
        assert np.isfinite(similarity).all() and len(similarity) == len(p)
        inventory.append(dict(scene=scene, references=len(refs), cutoff=cutoff, high=int((similarity >= cutoff).sum()),
                              low=int((similarity < cutoff).sum())))
        for ip, op in [('fullnative', 'native'), ('cardinal', 'cardinal')]:
            if opt.protocol != 'both' and opt.protocol != op:
                continue
            plan = 'plans/' + scene + '.' + ip + '.jsonl.gz'
            archive = 'traces/' + scene + '.' + op + '.jsonl.gz'
            verify(base, [plan, archive])
            jobs = list(records(base / plan))
            plans = {key(r): r for r in jobs}
            assert len(plans) == len(jobs)
            sampled = indexed(base / archive, 'actor', plans)
            mean = indexed(data / archive, 'mean', plans)
            for k, r in plans.items():
                _, arm, goal, _ = k
                assert r['group'] == ('high' if similarity[goal] >= cutoff else 'low')
                assert abs(similarity[goal] - r['similarity']) < 1e-6 and refs[cos[goal].argmax()] == r['nearest_training']
                row = dict(scene=scene, arm=arm, group=r['group'], goal=goal, trial=r['trial'], start=r['start'],
                           heading=r.get('heading', p[r['start'], 3]), seed=r['seed'], cosine=r['similarity'])
                policies = sampled[k], mean[k]
                for mode, episode in zip(MODES, policies):
                    row.update({mode + '_' + s: v for s, v in trace(episode, p, trans, d).items()})
                    for radius, tag in RADII:
                        for group in ('all', r['group']):
                            cell = (arm, group, mode, radius)
                            rescored[cell, 'n'] += 1
                            rescored[cell, 'reach'] += int(episode['reach_' + tag])
                            rescored[cell, 'correct_stop'] += int(episode['success_' + tag])
                pairs.append(row)
                if arm == 'matched':
                    matched.append(match(r, policies, tables))
            print(scene, op, len(plans), flush=True)
            del sampled, mean
    assert sum(r['high'] for r in inventory) == 797 and sum(r['low'] for r in inventory) == 5067
    save(out / 'inventory.csv', inventory)
    save(out / 'radii.csv', [
        dict(arm=a, group=g, mode=m, radius_m=t,
             **{k: rescored[(a,g,m,t), k] for k in ('n', 'reach', 'correct_stop')})
        for a, g, m, t in sorted({c for c, k in rescored})])
    n = Counter(r['arm'] for r in pairs)
    if opt.protocol != 'cardinal':
        assert n['random'] == 1440 and n['matched'] == 240
        matched_counts(matched, out)
    if opt.protocol != 'native':
        assert n['cardinal'] == 58640
    diagnostics = summarize(pairs, out)
    for r in diagnostics:
        if r['group'] == 'all':
            print(json.dumps({k: int(r[k]) if isinstance(r[k], np.integer) else r[k] for k in r}))
    print(json.dumps(n))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path, default=DEFAULT)
    ap.add_argument('--data', type=Path, default=ROOT)
    ap.add_argument('--output', type=Path, default=ROOT / 'checks')
    ap.add_argument('--protocol', choices=['both', 'native', 'cardinal'], default='both')
    main(ap.parse_args())
