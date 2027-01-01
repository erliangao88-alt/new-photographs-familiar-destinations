"""Recompute online training windows, optionally extracting public counts from local logs."""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FREEZE = json.loads((HERE / "provenance/freeze.json").read_bytes())
CAT = json.loads((HERE / "experiments/four_room_single/assets/catalog.json").read_bytes())
LAST = FREEZE["round"]
EVAL = FREEZE["evaluation_reference_indices"]
IDS = list(range(20))
ACTION = ("forward", "backward", "left", "right", "stop")
COLS = ("round", "total_steps", "samples", "successes", "completed_episodes", "timeouts", "optimizer_steps",
        "gradient_clips", "max_gradient_norm", "mean_reward", "approximate_kl", "clip_fraction",
        "post_update_mixed_kl", "post_update_state_kl_nats", "post_update_goal_kl_nats", "beta",
        "policy_loss", "value_loss", "successor_loss", "entropy", "total_loss", "route_loss", "learning_rate")


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return [{k: json.loads(v) for k, v in row.items()} for row in csv.DictReader(f)]


def extract(src, out):
    metrics, goals = [], {}
    cfg = json.loads((src / "config.json").read_bytes())
    assert cfg == json.loads((HERE / "provenance/config.json").read_bytes())
    with (src / "metrics.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            r = json.loads(line)
            n = r["round"]
            assert n == len(metrics) + 1 and r["total_steps"] == 8192*n
            assert r["optimizer_steps"] == 64
            assert r["sample_reuse_max"] == r["sample_reuse_min"] == 4
            assert r["active_goal_indices"] == IDS
            row = {k: r[k] for k in COLS}
            row.update(zip(ACTION, r["action_counts"]))
            row["short_relative_rms"] = r["bounded_sf_metrics"]["short_relative_rms"]
            assert all(math.isfinite(x) for x in row.values())
            metrics.append(row)
            if n <= LAST-150:
                continue
            for i in IDS:
                goals[n,i] = dict(round=n, goal_id=i, samples=r["goal_transition_counts"][i],
                                  successes=r["goal_success_counts"][i], ended=r["goal_completed_counts"][i],
                                  timeouts=0, successful_start_m=0., successful_path_m=0., successful_steps=0,
                                  return_sum=0., goal_kl_nats=r["post_update_goal_kl_by_id"][str(i)])
    assert len(metrics) == LAST and metrics[-1]["total_steps"] == FREEZE["steps"]
    counts = {k: [0,0] for k in goals}
    with (src / "episodes.jsonl").open("rb") as f:
        for line in f:
            # The round is written first in the source logs.
            if line.startswith(b'{"round": ') and int(line[10:line.index(b",")]) <= LAST-150:
                continue
            ep = json.loads(line)
            k = ep["round"], ep["goal_index"]
            if k[0] <= LAST-150:
                continue
            g = goals[k]
            assert CAT["room_order"][k[1]//5] == ep["scene"] and k[1]%5 == ep["local_goal_index"]
            counts[k][0] += 1
            counts[k][1] += int(ep["success"])
            g["timeouts"] += int(ep["timeout"])
            g["return_sum"] += ep["episode_return"]
            if ep["success"]:
                g["successful_start_m"] += ep["start_distance_m"]
                g["successful_path_m"] += ep["path_length_m"]
                g["successful_steps"] += ep["length"]
    for k, g in goals.items():
        assert counts[k] == [g["ended"], g["successes"]]
    save_csv(out/"online_rounds.csv", metrics)
    save_csv(out/"goal_rounds_last150.csv", list(goals.values()))


def performance(rows):
    def total(k):
        return sum(r[k] for r in rows)
    n, ok = total("ended"), total("successes")
    return dict(samples=total("samples"), ended=n, successes=ok, timeouts=total("timeouts"),
                success_fraction=ok/n if n else None, mean_episode_return=total("return_sum")/n if n else None,
                successful_start_m=total("successful_start_m")/ok if ok else None,
                successful_path_m=total("successful_path_m")/ok if ok else None,
                successful_steps=total("successful_steps")/ok if ok else None,
                post_update_goal_kl_nats=sum(r["samples"]*r["goal_kl_nats"] for r in rows)/total("samples"))


def optimizer(rows):
    means=("mean_reward","approximate_kl","clip_fraction","post_update_mixed_kl","post_update_goal_kl_nats",
           "post_update_state_kl_nats","value_loss","policy_loss","successor_loss","entropy","total_loss",
           "route_loss","short_relative_rms")
    d={k: sum(r[k] for r in rows)/len(rows) for k in means}
    steps=sum(r["samples"] for r in rows)
    d.update(optimizer_steps=sum(r["optimizer_steps"] for r in rows),
             gradient_clips=sum(r["gradient_clips"] for r in rows),
             max_gradient_norm=max(r["max_gradient_norm"] for r in rows), beta_end=rows[-1]["beta"],
             sf_short_absolute_rms=math.sqrt(d["successor_loss"]),
             sf_short_relative_rms_pooled=math.sqrt(sum(r["successor_loss"] for r in rows) /
                 sum(r["successor_loss"]/r["short_relative_rms"]**2 for r in rows)),
             action_fractions={a:sum(r[a] for r in rows)/steps for a in ACTION})
    return d


def summarize(src, output, check):
    metrics=read_csv(src/"online_rounds.csv")
    goals=read_csv(src/"goal_rounds_last150.csv")
    assert [m["round"] for m in metrics]==list(range(1,LAST+1))
    assert len(goals)==len({(r["round"],r["goal_id"]) for r in goals})==150*len(IDS)
    assert len(EVAL)==19 and set(EVAL)<set(IDS)
    for m in metrics:
        assert m["samples"]==sum(m[a] for a in ACTION)==8192
        assert m["total_steps"]==m["round"]*8192 and m["optimizer_steps"]==64
    for m in metrics[-150:]:
        goal_rows=[g for g in goals if g["round"]==m["round"]]
        assert sorted(r["goal_id"] for r in goal_rows)==IDS
        all_goals=performance(goal_rows)
        for key in ("samples","successes","timeouts","ended"):
            assert all_goals[key]==m["completed_episodes" if key=="ended" else key]
        assert abs(all_goals["post_update_goal_kl_nats"]-m["post_update_goal_kl_nats"])<1e-3
    summaries={}
    per_goal=[]
    for n in (50,150):
        panel=[g for g in goals if g["round"]>LAST-n]
        active=[g for g in panel if g["goal_id"] in EVAL]
        summaries[f"last{n}"]=dict(first_round=LAST-n+1,last_round=LAST,
            trained_20=performance(panel),evaluated_19=performance(active),
            all_training_updates=optimizer(metrics[-n:]))
        for i in EVAL:
            scene=CAT["room_order"][i//5]
            pose=CAT["rooms"][scene]["goal_pose_indices"][i%5]
            per_goal.append(dict(window=n,goal_id=i,scene=scene,pose=pose,
                                 **performance([g for g in panel if g["goal_id"]==i])))
    if check:
        assert summaries==json.loads((src/"windows.json").read_bytes())
        with (src/"evaluated_goals.csv").open(encoding="utf8",newline="") as f:
            assert list(csv.DictReader(f))==[{k:"" if v is None else str(v) for k,v in g.items()} for g in per_goal]
        print("Verified all 2,500 rounds, 3,000 goal-round entries, both online windows and 38 goal summaries.")
    if output:
        output.mkdir(exist_ok=True,parents=True)
        (output/"windows.json").write_text(json.dumps(summaries,indent=2,allow_nan=False)+"\n",encoding="utf8")
        save_csv(output/"evaluated_goals.csv",per_goal)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,help="Local training directory with metrics, episodes and config")
    p.add_argument("--output",type=Path,help="Fresh directory for recomputed summaries")
    a=p.parse_args()
    if a.run:
        if not a.output or a.output.exists():
            p.error("To extract logs, supply a new --output directory")
        a.output.mkdir(parents=True)
        extract(a.run,a.output)
    summarize(a.output if a.run else HERE/"records",a.output,not a.run)


if __name__=="__main__":
    main()
