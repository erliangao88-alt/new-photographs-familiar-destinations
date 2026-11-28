"""Audit paired action traces, rescore termination tolerances, and quantify associations.

Each goal has ten registered trials and equal weight. Bootstrap units are target
ground locations. Each draw retains their headings, both methods, and all trials.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy.stats import rankdata


HERE = Path(__file__).resolve().parent
RADII = (1., .5, .25)
ARMS = ("actor", "sf")
REPS = 5000
SEED = 11281665


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def angle(a, b):
    return abs((a - b + 180) % 360 - 180)


def read_trials(paths, arm, goals, plan):
    records = []
    seen = set()
    for path in paths:
        with path.open("rb") as stream:
            for line in stream:
                r = json.loads(line)
                key = r["goal"], r["trial"]
                if key in seen:
                    raise ValueError(f"Duplicate {arm}/{key}")
                seen.add(key)
                j, g = plan[key], goals[key[0]]
                assert all(r[k] == j[k] for k in ("group", "start", "seed"))
                poses, distances, actions = map(np.asarray, (r["poses_xzyaw"], r["distances_m"], r["actions"]))
                assert poses.shape == (len(distances), 3) and len(distances) == len(actions) + 1
                assert 1 <= len(actions) <= 500 and np.isfinite(poses).all() and np.isfinite(distances).all()
                assert np.isin(actions, range(5)).all() and 4 not in actions[:-1]
                assert abs(distances[0] - j["start_distance_m"]) < 1e-4
                stop = actions[-1] == 4
                assert stop == r["stop"] and (stop or (len(actions) == 500 and r["timeout"]))
                if "method" in r:
                    assert r["method"] == arm
                td = np.asarray(r["final_train_distances_m"])
                ta = np.asarray(r["final_train_angles_deg"])
                assert td.shape == ta.shape == (5,) and np.isfinite(td).all() and np.isfinite(ta).all()
                yaw_ok = angle(poses[:, 2], g["yaw"]) < 25
                for radius in RADII:
                    hits = np.flatnonzero((distances <= radius) & yaw_ok)
                    entered = len(hits) > 0
                    stopped = bool(stop and len(actions) in hits)
                    overlap = bool(stopped and ((td <= radius) & (ta < 25)).any())
                    assert not (yaw_ok[0] and distances[0] <= radius)
                    if radius == 1:
                        assert entered == r["entered_stop_zone"] and stopped == r["success"]
                        assert overlap == bool(stopped and r["final_train_zone_ids"])
                    rec = dict(goal=j["goal"], trial=j["trial"], start=j["start"], seed=j["seed"],
                               group=j["group"], cell=g["cell"], distance=j["start_distance_m"],
                               near=g["nearest_geo_m"], near_yaw=g["nearest_geo_heading_deg"],
                               similarity=g["similarity"], radius=radius, possible=g["possible"][radius],
                               possible_at_1m=g["possible"][1.],
                               entered=int(entered), stopped=int(stopped), shared_stop=int(overlap),
                               exclusive_stop=int(stopped and not overlap), entered_only=int(entered and not stopped),
                               steps=len(actions), path_m=r["path_m"], timeout=int(r["timeout"]),
                               first_hit=int(hits[0]) if entered else np.nan)
                    if overlap:
                        assert rec["possible"]
                    records.append(rec)
    if seen != set(plan):
        raise ValueError(f"{arm}: {len(seen)} of {len(plan)} planned trials, unmatched keys")
    return pd.DataFrame(records)


def pct(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y > 0, 100 * x / y, np.nan)


def estimate(point, boot):
    valid = np.asarray(boot)[np.isfinite(boot)]
    return dict(estimate=float(point) if np.isfinite(point) else None,
                ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else [None, None])


def cells_draw(n):
    return np.random.default_rng(SEED).multinomial(n, [1/n]*n, REPS)


def contrasts(rows):
    cells = np.sort(rows.cell.unique())
    draws = cells_draw(len(cells))
    key_groups = ("low", "high", "novel") if "low" in set(rows.group) else ("known",)
    summary, effects, diff_arms = {}, {}, {}
    for group in key_groups:
        mask = rows.group != "known" if group == "novel" else rows.group == group
        sub = rows[mask].copy()
        sub["n"] = 1
        cube = sub.groupby("cell").sum(numeric_only=True).reindex(cells, fill_value=0)
        summary[group] = dict(goals=int(sub.goal.nunique()), episodes=len(sub), cells=int(sub.cell.nunique()))
        if not len(sub):
            continue
        effects[group] = {}
        for arm in ARMS:
            arm_stats, ame = {}, {}
            keys = ("entered", "stopped", "shared_stop", "exclusive_stop", "entered_only", "timeout")
            arm_stats["counts"] = {k:int(sub[k+"_"+arm].sum()) for k in keys}
            for k, denominator in [(k,"n") for k in keys] + [
                    ("shared_stop","stopped_"+arm), ("entered_only","entered_"+arm)]:
                name = k if denominator == "n" else k+"_given_"+denominator.rsplit("_",1)[0]
                x, y = cube[k+"_"+arm].to_numpy(), cube[denominator].to_numpy()
                point, boot = pct(x.sum(), y.sum()), pct(draws @ x, draws @ y)
                arm_stats[name] = estimate(point, boot)
                ame[name] = (point, boot)
            joint = sub[sub.stopped_actor.astype(bool) & sub.stopped_sf.astype(bool)]
            success = sub[sub["stopped_"+arm].astype(bool)]
            arm_stats["steps_mean_given_stop"] = float(success["steps_"+arm].mean()) if len(success) else None
            arm_stats["steps_mean_both_successful"] = float(joint["steps_"+arm].mean()) if len(joint) else None
            arm_stats["path_m_mean_both_successful"] = float(joint["path_m_"+arm].mean()) if len(joint) else None
            summary[group][arm], effects[group][arm] = arm_stats, ame
        summary[group]["paired"] = {}
        diff_arms[group] = {}
        for k in ("entered", "stopped", "exclusive_stop", "entered_only"):
            a, b = sub[k+"_actor"].astype(bool), sub[k+"_sf"].astype(bool)
            d = tuple(v-u for u,v in zip(effects[group]["actor"][k], effects[group]["sf"][k]))
            diff_arms[group][k] = d
            summary[group]["paired"][k] = dict(both=int((a&b).sum()), neither=int((~a&~b).sum()),
                sf_rescued=int((~a&b).sum()), sf_lost=int((a&~b).sum()), sf_minus_actor_pp=estimate(*d))
    if {"low","high"} <= effects.keys():
        gap = {}
        for arm in ARMS:
            gap[arm]={}
            for k in ("entered","stopped","exclusive_stop","entered_only"):
                d = tuple(v-u for u,v in zip(effects["low"][arm][k], effects["high"][arm][k]))
                gap[arm][k]=estimate(*d)
        gap["difference_in_differences"]={}
        for k in ("entered", "stopped"):
            d = tuple(v-u for u,v in zip(diff_arms["low"][k], diff_arms["high"][k]))
            gap["difference_in_differences"][k] = estimate(*d)
        summary["high_minus_low_pp"]=gap
    return summary


def spatial_adjustments(rows):
    rows=rows.copy()
    rows["distance_bin"]=np.digitize(rows.near,[.5,1.,1.5,2.])
    rows["heading_bin"]=np.digitize(rows.near_yaw,[45.,135.])
    rows["start_bin"]=np.digitize(rows.distance,[1.,2.,3.])
    endpoints=[k+"_"+arm for k in ("entered","stopped") for arm in ARMS]
    cell=rows.groupby(["cell","group"])[endpoints].mean().unstack("group").dropna()
    weights = cells_draw(len(cell))
    within={}
    for name in endpoints:
        z=(cell[name]["high"]-cell[name]["low"]).to_numpy()
        within[name]=estimate(z.mean()*100,weights@z*(100/len(z)))
    strata=rows.groupby(["distance_bin","heading_bin","start_bin","group"])[endpoints].mean().unstack("group").dropna()
    n=rows.groupby(["distance_bin","heading_bin","start_bin"]).size().loc[strata.index]
    standard={}
    for k in endpoints:
        lo,hi=[np.average(strata[k][g],weights=n)*100 for g in ("low","high")]
        standard[k]=dict(low=lo,high=hi,diff_pp=hi-lo)
    return dict(within_cell=dict(n_cells=len(cell), high_minus_low_pp=within),
                geometry_standardized=dict(n_strata=len(n), episodes=int(n.sum()), rates=standard))


def continuous_similarity(rows):
    keys=["entered_"+a for a in ARMS]+["stopped_"+a for a in ARMS]
    goals=rows.groupby("goal")[["cell","similarity"]+keys].mean()
    values=goals[["similarity"]+keys].to_numpy()
    cluster=[np.where(goals.cell.to_numpy()==c)[0] for c in np.unique(goals.cell)]
    def corr(v):
        ranks=rankdata(v,axis=0)
        ranks-=ranks.mean(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (ranks[:,0] @ ranks[:,1:])/(np.linalg.norm(ranks[:,0])*np.linalg.norm(ranks[:,1:],axis=0))
    samples=np.random.default_rng(SEED+1).integers(0,len(cluster),size=(REPS,len(cluster)))
    boot=np.stack([corr(values[np.concatenate([cluster[j] for j in sample])]) for sample in samples])
    return {k:estimate(point,boot[:,j]) for j,(k,point) in enumerate(zip(keys,corr(values)))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",type=Path,default=HERE/"unpacked")
    p.add_argument("--registration",type=Path,default=HERE/"unpacked"/"actor_stage")
    p.add_argument("--actor",type=Path,nargs="+")
    p.add_argument("--sf",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    p.add_argument("--distances",type=Path,default=HERE/"unpacked"/"pairwise_kitchen_distances.npy")
    args=p.parse_args()
    pth=args.registration
    reg=read(pth/"preregistration.json")
    assert digest(pth/"plan.json")==reg["plan_sha256"] and digest(pth/"goals.json")==reg["goals_sha256"]
    goals={r["goal"]:r for r in read(pth/"goals.json")}
    plan={(r["goal"],r["trial"]):r for r in read(pth/"plan.json")}
    assert len(goals)==680 and len(plan)==6800
    assert digest(args.distances)==reg["distance_sha256"]
    distances=np.load(args.distances)
    known=[r for r in goals.values() if r["group"]=="known"]
    for g in goals.values():
        g["possible"]={r:any(distances[g["cell"],t["cell"]] <= 2*r+.0001 and
                            angle(g["yaw"],t["yaw"]) <= 50.0001 for t in known) for r in RADII}
        assert g["possible"][1.] == g["possible_train_overlap"]
    paths=dict(actor=args.actor or [args.stage/"actor.jsonl"],sf=args.sf or [args.stage/"sf.jsonl"])
    df={arm:read_trials(files,arm,goals,plan) for arm,files in paths.items()}
    fixed=["goal","trial","start","seed","group","cell","distance","near","near_yaw","similarity","radius","possible","possible_at_1m"]
    rows=df["actor"].merge(df["sf"],on=fixed,how="inner",suffixes=("_actor","_sf"),validate="one_to_one")
    assert len(rows)==len(RADII)*len(plan)
    result=dict(seed=SEED,cluster_replicates=REPS,cluster_unit="target ground position (all headings and paired trials retained)",
                plan_sha256=reg["plan_sha256"],goals_sha256=reg["goals_sha256"],
                units="Rates in percent; differences in percentage points. Endpoints use geodesic distance <= radius and absolute heading error <25 degrees. Equal trials per goal yield equal-goal weights. Spatial bootstrap intervals condition on the registered goal universe in this single room and do not represent across-room or across-training-seed uncertainty.",
                interpretation="Shared STOP means the terminal pose satisfies both the supplied and at least one training goal under the very same radius and yaw criterion; denominator of shared_stop_given_stopped is successful STOPs. Disjoint uses a conservative necessary overlap condition: center distance <=2*radius AND center heading gap <=50 degrees to the same trained target. Exclusive STOP counts remove observed shared terminal successes while retaining all trials. The within-cell contrast holds floor position fixed and weights common positions equally. Path and step comparisons restricted to both-successful trials describe that selected subset.",
                files_sha256={a:{x.name:digest(x) for x in paths[a]} for a in ARMS},radii={})
    for radius in RADII:
        sub=rows[rows.radius==radius]; novel=sub[sub.group!="known"]
        result["radii"][str(radius)]=dict(known=contrasts(sub[sub.group=="known"])["known"], all=contrasts(novel),
                    disjoint=contrasts(novel[~novel.possible]), possible_overlap=contrasts(novel[novel.possible]),
                    geometry=spatial_adjustments(novel))
        if radius<1:
            result["radii"][str(radius)]["disjoint_at_1m_fixed_cohort"]=contrasts(novel[~novel.possible_at_1m])
        if radius==1.:
            result["radii"][str(radius)]["spearman"]=continuous_similarity(novel)
            distant=sub[sub.distance>=1.]
            result["radii"][str(radius)]["start_at_least_1m"]=dict(
                known=contrasts(distant[distant.group=="known"])["known"],
                all=contrasts(distant[distant.group!="known"]))
    out=args.out or args.stage/"statistics"
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    rows.sort_values(["goal","trial","radius"]).to_csv(out/"paired_trials.csv",index=False)
    group_cols=["group","goal","cell","similarity","radius","possible"]
    endpoints=["entered_"+a for a in ARMS]+["stopped_"+a for a in ARMS]+["shared_stop_"+a for a in ARMS]
    rows.groupby(group_cols,as_index=False)[endpoints].sum().to_csv(out/"per_goal.csv",index=False)
    print(out,flush=True)


if __name__=="__main__":
    main()
