"""Re-score the archived episodes using Python 3.10+ and the standard library."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import zipfile


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "audit.zip"


def eligible(distances, poses, yaw):
    if len(distances) != len(poses):
        raise ValueError("Incomplete distance or pose history")
    return [d <= 1.0 and abs((p[2] - yaw + 180) % 360 - 180) < 25
            for d, p in zip(distances, poses)]


def score(archive, arm, plan, goals, swap=False):
    member = ("extra_" if swap else "") + arm + ".jsonl"
    seen = set()
    counts = defaultdict(Counter)
    with archive.open(member) as stream:
        for line in stream:
            row = json.loads(line)
            key = row["goal"], row["trial"]
            job = plan[key]
            if key in seen or any(row[k] != job[k] for k in ("start", "seed", "group")):
                raise ValueError(f"Trace does not match its assignment: {key}")
            seen.add(key)
            goal = goals[row["goal"]]
            poses = row["poses_xzyaw"]
            actions = row["actions"]
            if len(poses) != len(actions) + 1 or not 1 <= len(actions) <= 500:
                raise ValueError(f"Trace length mismatch: {key}")
            hit = eligible(row["distances_m"], poses, goal["yaw"])
            stop = actions[-1] == 4
            stopped = stop and hit[-1]
            if hit[0] or any(hit) != row["entered_stop_zone"] or stopped != row["success"]:
                raise ValueError(f"Outcome mismatch: {key}")
            group = goal["group"]
            total = counts[group]
            total.update(trials=1, arrived=any(hit), stopped=stopped)
            if swap:
                if row["cross_goal"] != job["cross_goal"]:
                    raise ValueError(f"Swapped goal mismatch: {key}")
                other = eligible(row["cross_distances_m"], poses, goals[row["cross_goal"]]["yaw"])
                total["other_stop"] += int(stop and other[-1])
            else:
                shared = any(d <= 1.0 and a < 25 for d, a in
                             zip(row["final_train_distances_m"], row["final_train_angles_deg"]))
                total["shared_stop"] += int(stopped and shared)
                if not goal["possible_train_overlap"]:
                    total.update(disjoint_trials=1, disjoint_stop=stopped)
    if seen != set(plan):
        raise ValueError(f"Missing assignments in {member}")
    return counts


def read_plan(archive, filename):
    jobs = json.loads(archive.read(filename))
    plan = {(r["goal"], r["trial"]): r for r in jobs}
    if len(plan) != len(jobs):
        raise ValueError(f"Duplicate assignments in {filename}")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    with zipfile.ZipFile(args.data) as archive:
        goals = {r["goal"]: r for r in json.loads(archive.read("actor_stage/goals.json"))}
        main_plan = read_plan(archive, "actor_stage/plan.json")
        swap_plan = read_plan(archive, "extra_plan.json")
        if (len(goals), len(main_plan), len(swap_plan)) != (680, 6800, 800):
            raise ValueError("Unexpected size of the registered evaluation")
        for arm in ("actor", "sf"):
            groups = score(archive, arm, main_plan, goals)
            print(f"\n{arm.upper()} | main study | arrived / correctly stopped / trials")
            for group in ("known", "low", "high"):
                v = groups[group]
                print(f"  {group:<6} {v['arrived']:4d} / {v['stopped']:4d} / {v['trials']}")
            lo, hi = groups["low"], groups["high"]
            novel = lo + hi
            gap = 100 * (hi["stopped"]/hi["trials"] - lo["stopped"]/lo["trials"])
            clean_gap = 100 * (hi["disjoint_stop"]/hi["disjoint_trials"]
                               - lo["disjoint_stop"]/lo["disjoint_trials"])
            print(f"  Held-out arrivals {novel['arrived']}; correct stops {novel['stopped']}; "
                  f"also valid for a training goal {novel['shared_stop']}")
            print(f"  High minus low correct stopping: {gap:.2f} pp; "
                  f"disjoint-goal subset: {clean_gap:.2f} pp.")
            swaps = score(archive, arm, swap_plan, goals, swap=True)
            print("  Goal exchange | supplied / alternative target STOPs / trials")
            for group in ("low", "high"):
                v = swaps[group]
                print(f"  {group:<6} {v['stopped']:4d} / {v['other_stop']:4d} / {v['trials']}")


if __name__ == "__main__":
    main()
