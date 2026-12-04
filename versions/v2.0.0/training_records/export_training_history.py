"""Compact export of the committed online training history, with explicit denominators."""
import argparse
import csv
import json
from pathlib import Path


def aggregate(rows):
    n_success = sum(r["successes"] for r in rows)
    completed = sum(r["completed_episodes"] for r in rows)
    samples = sum(r["samples"] for r in rows)
    updates = sum(r["optimizer_steps"] for r in rows)
    result = dict(first=rows[0]["round"], last=rows[-1]["round"], samples=samples,
                  successes=n_success, ended=completed, success_fraction=n_success/completed,
                  updates=updates, gradient_clips=sum(r["gradient_clips"] for r in rows))
    for name in ["mean_reward","post_update_mixed_kl","approximate_kl","clip_fraction",
                 "value_loss","successor_loss","entropy","short_relative_rms"]:
        result[name] = sum(r[name]*r["samples"] for r in rows)/samples
    for name in ["success_start_distance_mean","success_path_length_mean","success_episode_length_mean"]:
        result[name] = sum((r[name] or 0)*r["successes"] for r in rows)/n_success
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--freeze",type=Path,required=True)
    args=parser.parse_args()
    freeze=json.loads(args.freeze.read_bytes())
    args.output.mkdir(parents=True,exist_ok=True)
    retained={}
    fields=("round","total_steps","samples","successes","completed_episodes","timeouts",
            "mean_reward","post_update_mixed_kl","approximate_kl","clip_fraction","value_loss",
            "successor_loss","entropy","optimizer_steps","gradient_clips","success_start_distance_mean",
            "success_path_length_mean","success_episode_length_mean","learning_rate")
    with (args.run/"metrics.jsonl").open(encoding="utf-8-sig") as f:
        for line in f:
            r=json.loads(line)
            if r["round"]>freeze["round"]:continue
            row={k:r[k] for k in fields}
            row["short_relative_rms"]=r["bounded_sf_metrics"]["short_relative_rms"]
            if row["round"] in retained and row!=retained[row["round"]]:
                raise ValueError(f"Conflicting round {row['round']}")
            retained[row["round"]]=row
    rows=[retained[i] for i in range(1,freeze["round"]+1)]
    assert rows[-1]["total_steps"]==freeze["steps"]
    with (args.output/"online_rounds.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    windows=[("all",rows),("first50",rows[:50]),("middle50",rows[len(rows)//2-25:len(rows)//2+25]),
             ("last50",rows[-50:])]
    (args.output/"windows.json").write_text(json.dumps({k:aggregate(v) for k,v in windows},
                                                        indent=2),encoding="utf8")


if __name__=="__main__":
    main()
