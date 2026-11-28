"""Register matched counterfactual starts using gallery labels and room geometry only."""
import argparse
from collections import deque
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

SEED = 2026112809
PAIRS = 20
STARTS = 10


def graph_steps(neighbors):
    n = len(neighbors)
    edges = [set(int(j) for j in adj) - {i} for i, adj in enumerate(neighbors)]
    assert all(i in edges[j] for i, adj in enumerate(edges) for j in adj)
    steps = np.full((n, n), 32767, dtype=np.int16)
    for src in range(n):
        steps[src, src] = 0
        pending = deque([src])
        while pending:
            cell = pending.popleft()
            for nxt in edges[cell]:
                if steps[src, nxt] == 32767:
                    steps[src, nxt] = steps[src, cell] + 1
                    pending.append(nxt)
    assert steps.max() < 32767
    return steps


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main(out, gallery, distances_path, assets):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    goals = json.loads(gallery.read_bytes())
    distances = np.load(distances_path)
    with np.load(assets / "cardinal/FloorPlan1.npz") as src:
        moves = src["transitions"][:, :2].reshape(-1, 4, 2) // 4
        positions = src["poses"][::4][:, [0, 2]]
    steps = graph_steps(moves[:, :, 0])
    cells = np.arange(len(steps))[:, None]
    # All first translations that strictly shorten a shortest path on the grid.
    best = steps[moves[:, :, 0]] == steps[:, None, :] - 1
    assert np.array_equal(moves[:, :, 1], np.roll(moves[:, :, 0], 2, axis=1))
    results, jobs = [], []
    for group in ["low", "high"]:
        eligible = [g for g in goals if g["group"] == group]
        pairs = list(combinations(eligible, 2))
        used_cells = set()
        for which in rng.permutation(len(pairs)):
            a, b = pairs[int(which)]
            ca, cb = a["cell"], b["cell"]
            if ca in used_cells or cb in used_cells:
                continue
            center_gap = float(np.linalg.norm(positions[ca] - positions[cb]))
            if center_gap <= 2.00001:
                continue
            # Balance orientation such that A is not always forward.
            da, db = distances[:, ca], distances[:, cb]
            common = (np.minimum(da, db) >= 1.25) & (np.abs(da-db) <= .500001)
            # A/B must not admit any common graph-shortest first translation.
            common &= ~(best[:, :, ca] & best[:, :, cb]).any(axis=1)
            downhill = best[:, :, ca] & np.roll(best[:, :, cb], 2, axis=1)
            downhill &= (distances[moves[:, :, 0], ca] + .02 < da[:, None])
            downhill &= (distances[moves[:, :, 1], ca] > da[:, None] + .02)
            downhill &= (distances[moves[:, :, 1], cb] + .02 < db[:, None])
            downhill &= (distances[moves[:, :, 0], cb] > db[:, None] + .02)
            viable = np.flatnonzero(common & downhill.any(axis=1))
            if len(viable) < STARTS:
                continue
            used_cells.update([ca, cb])
            pair_id = 1 + len(results)
            info = dict(pair_id=pair_id, group=group, goal_a=a["goal"], goal_b=b["goal"],
                        center_separation_m=center_gap, eligible_start_cells=len(viable), trials=[])
            for trial, cell in enumerate(rng.choice(viable, STARTS, replace=False), 101):
                yaw = int(np.flatnonzero(downhill[cell])[0])
                a_forward = trial % 2 == 1
                if not a_forward:
                    yaw = (yaw+2) % 4
                start = int(cell)*24 + yaw*6
                seed = int(rng.integers(0, 2**32, dtype=np.int64))
                info["trials"].append(dict(trial=trial, start=start, seed=seed, a_forward=a_forward,
                                           center_distance_a=float(da[cell]), center_distance_b=float(db[cell]),
                                           graph_steps_a=int(steps[cell,ca]), graph_steps_b=int(steps[cell,cb])))
                for goal, cross_goal, arm, distance in ((a,b,"A",da[cell]),(b,a,"B",db[cell])):
                    yaw_error = abs((yaw*90-goal["yaw"]+180)%360-180)
                    jobs.append(dict(goal=goal["goal"], trial=trial, start=start, seed=seed,
                                     group=group, similarity=goal["similarity"], start_distance_m=float(distance),
                                     initial_heading_error_deg=float(yaw_error), cross_goal=cross_goal["goal"],
                                     pair_id=pair_id, arm=arm))
            results.append(info)
            if len(used_cells) == 2*PAIRS:
                break
        if len(used_cells) != 2*PAIRS:
            raise ValueError(f"Only {len(used_cells)//2} pairs for {group}; inspect constraints.")
    assert len(jobs)==2*2*PAIRS*STARTS and len({(r["goal"],r["trial"]) for r in jobs})==len(jobs)
    write_json(out/"extra_plan.json",jobs)
    write_json(out/"swap_pairs.json",dict(split_seed=SEED, gallery_sha256=sha256(gallery.read_bytes()).hexdigest(),
        plan_sha256=sha256((out/"extra_plan.json").read_bytes()).hexdigest(), protocol=dict(
        same_similarity_group=True, same_start_and_seed=True, center_euclidean_gt_m=2,
        min_start_geodesic_center_m=1.25, max_geodesic_difference_m=.5,
        direction="One graph-shortest first translation for A is opposite one for B. The sets of all first translations on shortest cardinal-grid paths are disjoint. Both designated translations also agree with the continuous geodesic field.",
        movement_gain_margin_m=.02, within_pair_positions_without_replacement=STARTS,
        one_goal_position_per_group=True, candidate_sampling="Fixed shuffled candidates; image outcomes and policy predictions excluded."),
        pairs=results))
    print(len(results), len(jobs), (out/"extra_plan.json").stat().st_size)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--gallery', type=Path, required=True)
    ap.add_argument('--distances', type=Path, required=True)
    ap.add_argument('--assets', type=Path, required=True, help='window1218_assets directory')
    args = ap.parse_args()
    main(args.out, args.gallery, args.distances, args.assets)
