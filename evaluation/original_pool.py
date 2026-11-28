"""Enumerate the publicly archived target-state pool (no policy or reward needed).

Run: python original_pool.py /path/to/four_h5_files --out /path/to/results
Dependencies: numpy, h5py, scipy. All state IDs are zero-based.
"""
import argparse
import csv
import hashlib
import itertools
import json
from collections import deque
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr


TRAIN = {
    "bathroom_02": [26, 37, 43, 53, 69],
    "bedroom_04": [134, 264, 320, 384, 387],
    "kitchen_02": [368, 90, 136, 207, 157, 329],
    "living_room_08": [193, 92, 135, 206, 228, 254],
}
COMMIT = "8a0c76575a3b793b949616663e5e8f4f134d57b3"
SOURCE = "https://github.com/shamanez/VUSFA-Variational-Universal-Successor-Features-Approximator/blob/" + COMMIT
ARCHIVE = "https://vision.stanford.edu/yukezhu/thor_v1_scene_dumps.zip"


def graph_distances_to(graph, target):
    """Distances in action steps from every source to the given target."""
    reverse = [[] for _ in graph]
    for state, actions in enumerate(graph):
        for destination in actions:
            if destination >= 0:
                reverse[destination].append(state)
    result = np.full(len(graph), -1, dtype=int)
    result[target] = 0
    queue = deque([target])
    while queue:
        dest = queue.popleft()
        for pred in reverse[dest]:
            if result[pred] == -1:
                result[pred] = result[dest] + 1
                queue.append(pred)
    return result


def read_room(folder, room):
    path = folder / (room + ".h5")
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    with h5py.File(path, "r") as scene:
        feature = scene["resnet_feature"][:, 0, :].astype("float64")
        graph = scene["graph"][:]
        distance = scene["shortest_path_distance"][:]
    assert graph.shape == (len(feature), 4) and feature.shape[1] == 2048
    norms = np.linalg.norm(feature, axis=1, keepdims=True)
    assert np.all(norms > 0) and np.isfinite(feature).all()
    feature /= norms
    anchors = np.array(sorted(TRAIN[room]), dtype=int)
    for anchor in anchors:
        np.testing.assert_array_equal(graph_distances_to(graph, anchor), distance[:, anchor])
    return anchors, distance[:, anchors], np.clip(feature @ feature[anchors].T, -1, 1), digest.hexdigest()


def rows_for(room, data, excluded=None):
    anchors, distance, similarity, _ = data
    retained = anchors != excluded if excluded is not None else np.ones(len(anchors), dtype=bool)
    anchors, distance, similarity = anchors[retained], distance[:, retained], similarity[:, retained]
    # For equally near or similar goals, report the smallest reference state ID.
    safe_distance = np.where(distance >= 0, distance, np.iinfo(np.int32).max)
    visual_indices, spatial_indices = similarity.argmax(1), safe_distance.argmin(1)
    for state in range(len(distance)):
        if state in anchors:
            continue
        v, s = visual_indices[state], spatial_indices[state]
        d = int(distance[state, s])
        yield dict(room=room, state=state, nearest_visual_train=int(anchors[v]),
                   max_cos=float(similarity[state, v]), nearest_graph_train=int(anchors[s]) if d >= 0 else None,
                   graph_steps=d if d >= 0 else None)


def summary(rows):
    cos = np.array([r["max_cos"] for r in rows])
    steps = np.array([-1 if r["graph_steps"] is None else r["graph_steps"] for r in rows])
    assert not (steps == 0).any()
    near = (steps > 0) & (steps <= 2)
    far = steps > 2
    reachable = steps > 0
    bands = {}
    for low, high, label in [(1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 8, "5-8"), (9, 10000, "9+"), (-1, -1, "unreachable")]:
        selected = cos[(steps >= low) & (steps <= high)]
        bands[label] = {"n": len(selected), "mean": float(np.mean(selected)) if len(selected) else None}
    return dict(n=len(rows), reachable=int(reachable.sum()), unreachable=int((~reachable).sum()),
                near_n=int(near.sum()), near_share_all=float(near.mean()), near_share_reachable=float(near.sum()/reachable.sum()),
                far_n=int(far.sum()), near_mean=float(cos[near].mean()), far_mean=float(cos[far].mean()),
                near_median=float(np.median(cos[near])), far_median=float(np.median(cos[far])),
                difference=float(cos[near].mean()-cos[far].mean()), bands=bands,
                spearman_steps_similarity_reachable=float(spearmanr(steps[reachable],cos[reachable]).statistic))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("data", type=Path)
    args.add_argument("--out", type=Path, default=Path(__file__).parent)
    cfg = args.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    rooms = {room: read_room(cfg.data, room) for room in TRAIN}
    per_room = {room: list(rows_for(room, data)) for room, data in rooms.items()}
    rows = [item for room_rows in per_room.values() for item in room_rows]
    survey = dict(archive=ARCHIVE, source_task_list=SOURCE+"/6.USF-A3C-Dep-VAR-S/constants.py#L32-L37",
                  source_reader=SOURCE+"/6.USF-A3C-Dep-VAR-S/scene_loader.py", feature_slot=0,
                  metric="maximum cosine with same-room retained reference features; graph distance is separately minimized",
                  unreachable="included in whole-candidate denominator, excluded from finite-distance correlation and near/far cosine contrast",
                  train_ids=TRAIN, sha256={room: data[-1] for room, data in rooms.items()},
                  per_room={room:summary(r) for room,r in per_room.items()}, pooled=summary(rows))
    save_csv(cfg.out/"original_pool.csv", rows)
    cases = []
    detail = []
    for omit_kitchen, omit_living in itertools.product(TRAIN["kitchen_02"],TRAIN["living_room_08"]):
        omitted={"kitchen_02":omit_kitchen,"living_room_08":omit_living}
        variant = [item for room,data in rooms.items() for item in rows_for(room,data,omitted.get(room))]
        s=summary(variant)
        cases.append(dict(omit_kitchen=omit_kitchen, omit_living=omit_living, **{k:v for k,v in s.items() if k!="bands"}))
        detail.extend(dict(omit_kitchen=omit_kitchen,omit_living=omit_living,**item) for item in variant)
        if (omit_kitchen, omit_living) == (368, 206):
            # This particular choice is explicitly listed in upstream model directory 5.
            survey["source5_20_goals"] = {
                "source": SOURCE + "/5.USF-Dep-Policy-A3C/constants.py#L30-L35",
                "train_ids": {room: [a for a in ids if a != omitted.get(room)] for room, ids in TRAIN.items()},
                "per_room": {room: summary([r for r in variant if r["room"] == room]) for room in TRAIN},
                "pooled": s,
            }
            save_csv(cfg.out/"original_pool_source5_20.csv", variant)
    save_csv(cfg.out/"original_pool_36_summary.csv", cases)
    save_csv(cfg.out/"original_pool_36_targets.csv", detail)
    survey["range_36"]={k:[min(c[k] for c in cases),max(c[k] for c in cases)] for k in cases[0] if k not in {"omit_kitchen","omit_living"}}
    (cfg.out/"original_pool.json").write_text(json.dumps(survey, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"base":survey["pooled"],"sensitivity":survey["range_36"]},indent=2))


if __name__=="__main__":
    main()
