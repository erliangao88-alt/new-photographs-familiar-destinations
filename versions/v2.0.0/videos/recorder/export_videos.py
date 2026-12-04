"""Publish and decode-check real first-person routes from the frozen four-room Actor."""
import argparse
import hashlib
import json
import subprocess
import os
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

from videos import FPS, HEIGHT, HIDDEN, WIDTH, _encoder, save_video

PROJECT = Path(os.environ["VUSFA_ROOT"])/"experiments/four_room"
sys.path.insert(0, str(PROJECT))
from watch_rooms import GOAL_NAMES, ROOM_NAMES

CFG = json.loads((HERE / "freeze.json").read_bytes())
CAT = json.loads((PROJECT / "assets/catalog.json").read_bytes())
ROUTES = HERE / "routes"
DEST = Path(os.environ.get("VUSFA_MOVIE_OUTPUT", HERE/"encoded"))
AUDIT = HERE / "video_verification.json"


def verify_frame(path, stamp, reference):
    # Decode the native 224x224 camera tile directly from the published MP4.
    args = [_encoder(), "-v", "error", "-ss", f"{stamp:.6f}", "-i", str(path),
            "-frames:v", "1", "-vf", "crop=224:224:8:7:exact=1", "-pix_fmt", "rgb24",
            "-threads", "1", "-f", "rawvideo", "pipe:1"]
    raw = subprocess.run(args, check=True, stdout=subprocess.PIPE, creationflags=HIDDEN).stdout
    decoded = np.frombuffer(raw, np.uint8).reshape(224, 224, 3)
    mae = float(np.abs(decoded.astype(np.int16)-reference.astype(np.int16)).mean())
    if mae > 12:
        raise ValueError(f"Decoded frame mismatch in {path}, MAE {mae:.2f}")
    return round(mae, 3)


def publish(npz, meta):
    i = int(meta["goal_index"])
    scene = meta["scene"]
    local = int(meta["local_goal_index"])
    assert 0 <= i < 20 and i != 7 and scene == CAT["room_order"][i//5] and i%5 == local
    assert meta["goal_label"] == CAT["rooms"][scene]["labels"][local]
    name = GOAL_NAMES[meta["goal_label"]]
    fname = f"{i:02d}_{ROOM_NAMES[scene]}_{name}.mp4"
    vid = DEST / fname
    with np.load(npz, allow_pickle=False) as d:
        rgb, actions = d["rgb"], d["actions"]
        poses = d["poses"].astype(float)
        goal_pos = d["goal_pose"].astype(float)
        dist, angles = d["distance_m"], d["heading_error_deg"]
        n = len(actions)
        assert meta["terminal"] == "successful_STOP" and int(d["checkpoint_round"]) == CFG["round"]
        assert str(d["terminal"]) == meta["terminal"] and int(d["goal_index"]) == i
        assert rgb.dtype == np.uint8 and rgb.shape == (n+1,224,224,3) and poses.shape == (n+1,4)
        assert n == meta["steps"] and n >= 2 and np.all(actions[:-1] < 4) and actions[-1] == 4
        assert dist.shape == angles.shape == (n+1,) and dist[0]>=3 and dist[-1]<=1 and angles[-1]<25
        assert np.allclose(np.abs((poses[:,3]-goal_pos[3]+180)%360-180),angles,atol=.001)
        euclid = np.linalg.norm(poses[0,[0,2]] - goal_pos[[0,2]])
        walked = np.linalg.norm(np.diff(poses[:,[0,2]],axis=0),axis=1).sum()
        assert np.allclose([euclid,walked,dist[0],dist[-1]], [meta["start_euclidean_m"],
            meta["walked_m"], meta["start_distance_m"], meta["end_distance_m"]], atol=.001)
        assert walked >= 1.99 and len({hashlib.blake2s(x).digest() for x in rgb}) >= 4
        assert np.array_equal(rgb[-1],rgb[-2])
        total = save_video(vid, rgb, actions, d["goal_rgb"], f"{ROOM_NAMES[scene]} · {name}", dist[0], poses)
        assert total==len(rgb)+2*(FPS-1)
        first=verify_frame(vid,0,rgb[0])
        final=verify_frame(vid,(total-1)/FPS,rgb[-1])
    return dict(**meta, label_zh=name,filename=fname, bytes=vid.stat().st_size, fps=FPS,
                duration_s=total/FPS, resolution=[WIDTH,HEIGHT], coded_frames=total,
                first_decoded_camera_mae=first,final_decoded_camera_mae=final,
                file_sha256=hashlib.sha256(vid.read_bytes()).hexdigest(), checked=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--finish", action="store_true")
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    reports=json.loads(AUDIT.read_bytes()) if AUDIT.exists() else {}
    for npz in sorted(ROUTES.glob("goal_*.npz")):
        meta=json.loads(npz.with_suffix(".json").read_bytes())
        key=str(meta["goal_index"])
        if key in reports:
            old=reports[key]
            if old["seed"] != meta["seed"] or not (DEST / old["filename"]).is_file():
                raise RuntimeError(f"Unexpected previously exported clip for {key}")
            continue
        reports[key]=publish(npz,meta)
        AUDIT.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
        print("verified", reports[key]["filename"],flush=True)
    if not args.finish:
        return
    rows=sorted(reports.values(),key=lambda x:x["goal_index"])
    assert len(rows)==len(list(DEST.glob("*.mp4")))
    observed={x["goal_index"] for x in rows}
    fine=json.loads((HERE / "fine_grid_exceptions.json").read_bytes())
    audit=json.loads((HERE / "start_candidates.json").read_bytes())
    missing=set(range(20)) - observed - {7}
    assert missing <= {11,17},f"Missing video for reachable target(s): {missing}"
    lines=[f"四房间第一视角导航录像｜第 {CFG['round']} 轮", "",
           f"冻结训练权重后实走，{len(rows)} 个目标各录制 1 次成功停车。所有录像采用每秒 {FPS} 帧，开头与终步各停留 1 秒，方便核对起点和停车画面。",
           "左侧为机器人第一视角，右侧为训练目标的参考照片。每个动作对应下一帧，图像来自仿真器相机。",
           "起点到目标按房间内最短可行走距离计，至少 3 米；直线距离与轨迹实际移动距离另列。成功要求机器人主动 STOP，终点可行走距离不超过 1 米，朝向误差小于 25 度。",
           "文件名按训练时的目标编号排序。以下录像均来自同一权重。", "",
           "编号  房间  目标  起点可行走/直线距离  实走距离  步数  停车距离/朝向误差"]
    for x in rows:
        lines.append(f"{x['goal_index']:02d}  {ROOM_NAMES[x['scene']]}  {x['label_zh']}  "
            f"{x['start_distance_m']:.3f}/{x['start_euclidean_m']:.3f} 米  {x['walked_m']:.3f} 米  "
            f"{x['steps']} 步  {x['end_distance_m']:.3f} 米/{x['end_heading_error_deg']:.1f}°")
    extra=[x for x in rows if x.get("start_protocol")=="native_checked_continuous"]
    for x in extra:
        lines.append(f"目标 {x['goal_index']:02d} 的录像从原生仿真器验证可用的连续位置开始。")
    lines += ["", "距离资格核对"]
    for i in sorted(missing):
        scene=CAT["room_order"][i//5]
        name=GOAL_NAMES[CAT["rooms"][scene]["labels"][i%5]]
        lines.append(f"{i:02d} {ROOM_NAMES[scene]} · {name}，标准随机起点最远 {audit[str(i)]['maximum_geodesic_m']:.3f} 米，"
                     f"细网格可达中心最远 {fine[str(i)]['max_geo_on_centers_m']:.3f} 米。")
        if i==11:
            lines.append(f"   测绘可通行区域内的最短路上界为 {fine[str(i)]['continuous_polygon_geodesic_upper_bound_m']:.3f} 米。")
        if i==17:
            checks=[json.loads(line) for line in (HERE/"attempts.jsonl").read_text().splitlines()]
            probes=[r for r in checks if r.get("goal_index")==i and r["result"]=="native_move_check"]
            attempts=sum(len(r["tested_yaws"]) for r in probes)
            assert attempts and all(r["max_move_m"] < 0.01 for r in probes)
            lines.append(f"   边界上测到绕障距离略超 3 米的候选位姿，原生仿真核查的 {attempts} 次平移动作全部受阻。")
    (DEST / "录像索引.txt").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    print("finished",len(rows),DEST,flush=True)


if __name__=="__main__":
    main()
