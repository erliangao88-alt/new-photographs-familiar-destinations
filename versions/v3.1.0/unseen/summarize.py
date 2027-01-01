"""Paired endpoint summaries, grouped by scene and target image."""
import csv
from pathlib import Path

import numpy as np

MODES = ('sampled', 'mean')
EVENTS = ('reach', 'correct_stop', 'timeout')
SUPPORT = ('FloorPlan2', 'FloorPlan3', 'FloorPlan202', 'FloorPlan203')


def save(path, rows):
    with Path(path).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(pairs, arm, output, common):
    # Each target contributes ten trials to both policies. Preserve room and
    # similarity cell sizes, and draw one shared set of targets for both modes.
    goals = {}
    labels = [m + '_' + e for m in MODES for e in EVENTS]
    for r in pairs:
        key = (r['scene'], r['group'], r['goal'])
        goals.setdefault(key, []).append([r[k] for k in labels])
    cells = {}
    for (scene, group, _), obs in sorted(goals.items()):
        assert len(obs) == 10
        cells.setdefault((scene, group), []).append(np.sum(obs, axis=0))
    rng = np.random.default_rng(20270101)
    observed = {}
    draws = {}
    sizes = {}
    for key, cell in cells.items():
        y = np.array(cell, dtype=np.int32)
        values, freqs = np.unique(y, axis=0, return_counts=True)
        observed[key] = y.mean(axis=0) / 10.
        draws[key] = rng.multinomial(len(y), freqs / len(y), size=10000) @ values / (10. * len(y))
        sizes[key] = len(cell)
    assert {scene for scene, g in cells if g == 'high'} == set(SUPPORT)
    for g in ('all', 'high', 'low'):
        keys = [k for k in cells if g == 'all' or k[1] == g]
        def pooled(z):
            x = np.average([z[k] for k in keys], weights=[sizes[k] for k in keys], axis=0)
            return x[..., 3:] - x[..., :3]
        estimate = pooled(observed)
        lo, hi = np.quantile(pooled(draws), [.025, .975], axis=0)
        for i, event in enumerate(EVENTS):
            row = output[arm, g, event]
            assert abs(row['mean_minus_sampled_pp'] - 100 * estimate[i]) < 1e-7
            row.update(lower95_pp=100 * lo[i], upper95_pp=100 * hi[i])
    def contrast(z):
        return np.mean([z[s, 'high'] - z[s, 'low'] for s in SUPPORT], axis=0)
    x, b = contrast(observed), contrast(draws)
    for m, a, d in [('sampled', x[:3], b[:, :3]), ('mean', x[3:], b[:, 3:]),
                    ('mean_minus_sampled', x[3:] - x[:3], b[:, 3:] - b[:, :3])]:
        lo, hi = np.quantile(d, [.025, .975], axis=0)
        for i, event in enumerate(EVENTS):
            common.append(dict(arm=arm, mode=m, event=event, rooms=' '.join(SUPPORT),
                               high_minus_low_pp=100 * a[i], lower95_pp=100 * lo[i], upper95_pp=100 * hi[i]))


def summarize(data, out):
    rows = {}
    diagnostics = []
    rooms = []
    unit = []
    budgets = []
    common = []
    for arm in ('random', 'matched', 'cardinal'):
        pairs = [r for r in data if r['arm'] == arm]
        if not pairs:
            continue
        pairs.sort(key=lambda r: (r['scene'], r['group'], r['goal'], r['trial']))
        for g in ('all', 'high', 'low'):
            group = [r for r in pairs if g == 'all' or r['group'] == g]
            for mode in MODES:
                v = lambda f: np.array([r[mode + '_' + f] for r in group])
                hit, stop, t, steps = v('reach'), v('correct_stop'), v('timeout'), v('steps')
                passages = hit - stop
                assert np.all(passages >= 0)
                diagnostics.append(dict(arm=arm, group=g, mode=mode, n=len(group), reach=hit.sum(),
                    correct_stop=stop.sum(), timeout=t.sum(), wrong_stop=len(group)-t.sum()-stop.sum(),
                    pass_no_correct=passages.sum(), pass_timeout=(passages*t).sum(),
                    pass_wrong_stop=(passages*(1-t)).sum(), pass_then_outside=v('left').sum(),
                    position_only_reach=v('position').sum(), mean_steps=steps.mean(), median_steps=np.median(steps),
                    mean_path_m=v('path_m').mean()))
                first = v('first_hit')
                for k in (25, 50, 100, 250, 500):
                    budgets.append(dict(arm=arm, group=g, mode=mode, decision_limit=k, n=len(group),
                        reached=int(((first >= 0) & (first <= k)).sum()),
                        correct_stop=int(((stop == 1) & (steps <= k)).sum()),
                        still_exploring=int(((steps > k) | ((steps == k) & (t == 1))).sum())))
            for event in EVENTS:
                a, b = (np.asarray([r[m + '_' + event] for r in group]) for m in MODES)
                rows[arm, g, event] = dict(arm=arm, group=g, event=event, trials=len(group),
                     sampled=a.sum(), mean=b.sum(), both=(a*b).sum(), sampled_only=(a>b).sum(),
                     mean_only=(b>a).sum(), neither=((a+b)==0).sum(), mean_minus_sampled_pp=(b-a).mean()*100.,
                     lower95_pp='', upper95_pp='')
        grouped = {}
        for r in pairs:
            grouped.setdefault((r['scene'], r['group'], r['goal']), []).append(r)
        for level in ('room', 'target'):
            buckets = {}
            for (scene, g, goal), obs in grouped.items():
                buckets.setdefault((scene, g, goal if level == 'target' else None), []).extend(obs)
            for (scene, g, goal), obs in buckets.items():
                assert len(obs) == 10 if level == 'target' else len(obs) % 10 == 0
                row = dict(arm=arm, scene=scene, group=g)
                if level == 'target':
                    row.update(goal=goal, cosine=obs[0]['cosine'])
                row.update(n=len(obs))
                for m in MODES:
                    for event in EVENTS:
                        field = m + '_' + event
                        row[field] = sum(r[field] for r in obs)
                (rooms if level == 'room' else unit).append(row)
        if arm in ('random', 'cardinal'):
            bootstrap(pairs, arm, rows, common)
    save(out / 'paired_effects.csv', list(rows.values()))
    save(out / 'pooled_diagnostics.csv', diagnostics)
    save(out / 'decision_budgets.csv', budgets)
    save(out / 'by_room.csv', rooms)
    save(out / 'by_target.csv', unit)
    if any(row['arm'] == 'random' for row in rooms):
        gallery = {(r['scene'], r['group']): r['n']//10 for r in rooms if r['arm'] == 'cardinal'}
        if not gallery:
            with (out / 'inventory.csv').open(encoding='utf8') as f:
                for r in csv.DictReader(f):
                    for g in ('high', 'low'):
                        gallery[r['scene'], g] = int(r[g])
        calibrated = []
        for scene in sorted({r['scene'] for r in rooms}):
            cells = [r for r in rooms if r['arm'] == 'random' and r['scene'] == scene]
            weights = [gallery[scene, r['group']] for r in cells]
            for mode in MODES:
                rates = {e: np.average([r[mode+'_'+e]/r['n'] for r in cells], weights=weights) for e in EVENTS}
                calibrated.append(dict(scene=scene, mode=mode, gallery_views=sum(weights), **rates))
        save(out / 'gallery_weighted_native_rates.csv', calibrated)
    save(out / 'common_support.csv', common)
    save(out / 'paired_episodes.csv', data)
    return diagnostics
