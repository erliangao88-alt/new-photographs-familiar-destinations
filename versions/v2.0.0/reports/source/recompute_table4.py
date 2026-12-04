"""Recompute the two Table 4 estimands from the frozen native Actor trajectories."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[2] / "evaluation"
ROOMS = ("FloorPlan1", "FloorPlan201", "FloorPlan301", "FloorPlan401")
GROUPS = ("low", "high")


def native_goal_clusters():
    cells = defaultdict(dict)
    trial_ids = set()
    for room in ROOMS:
        for part in ("native", "expanded"):
            with (DATA / f"{room}.{part}.actor.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    episode = json.loads(line)
                    if episode["experiment"] != "heldout":
                        continue
                    goal = episode["goal"]
                    identity = (room, goal, episode["trial"])
                    if identity in trial_ids:
                        raise ValueError(f"Duplicate episode {identity}")
                    trial_ids.add(identity)
                    cell = (room, episode["group"], episode["possible_overlap"])
                    cells[cell].setdefault(goal, []).append(int(episode["success_1m"]))

    clusters = [starts for goals in cells.values() for starts in goals.values()]
    if len(clusters) != 2690 or any(len(starts) != 10 for starts in clusters):
        raise ValueError("Expected 2,690 goal clusters with ten starts each")
    return cells


def group_rates(keys, counts, replicates):
    return np.average([replicates[key] for key in keys],
                      weights=[counts[key] for key in keys], axis=0)


def estimate_and_interval(contrasts):
    return 100 * np.r_[contrasts[0], np.quantile(contrasts[1:], [.025, .975])]


def format_result(values):
    return f"{values[0]:+.2f} [{values[1]:+.2f}, {values[2]:+.2f}]"


def main():
    cells = native_goal_clusters()
    counts, replicates = {}, {}
    rng = np.random.default_rng(19591204)
    for room in ROOMS:
        for group in GROUPS:
            for overlaps in (False, True):
                key = (room, group, overlaps)
                rates = np.asarray(list(cells[key].values())).mean(axis=1)
                counts[key] = len(rates)
                draws = rng.integers(len(rates), size=(4000, len(rates)))
                replicates[key] = np.r_[rates.mean(), rates[draws].mean(axis=1)]

    reference = json.loads((DATA / "native.actor.census.json").read_bytes())
    original = reference["room_equal_population_weighted_high_minus_low"]
    print("1 m correct STOP: high minus low (percentage points), 95% goal-cluster intervals")
    for name, strata in (("all", (False, True)), ("possible", (True,)), ("disjoint", (False,))):
        rates = {
            (room, group): group_rates([(room, group, overlap) for overlap in strata],
                                       counts, replicates)
            for room in ROOMS for group in GROUPS
        }
        room_equal = estimate_and_interval(np.mean(
            [rates[room, "high"] - rates[room, "low"] for room in ROOMS], axis=0))
        pooled_rates = {
            group: group_rates([(room, group, overlap) for room in ROOMS for overlap in strata],
                               counts, replicates)
            for group in GROUPS
        }
        pooled = estimate_and_interval(pooled_rates["high"] - pooled_rates["low"])
        archived = original[f"success_1m/{name}"]
        np.testing.assert_allclose(room_equal, [archived["estimate_pp"], *archived["ci95_pp"]],
                                   atol=1e-8, rtol=0)
        print(f"{name:8}  room-equal {format_result(room_equal)}  pooled {format_result(pooled)}")


if __name__ == "__main__":
    main()
