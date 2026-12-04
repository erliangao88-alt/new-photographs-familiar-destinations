"""Read the four-room trainer's committed JSON records without loading the model."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import time

from watch_rooms import room_lines


ROOT = Path(__file__).resolve().parent
SF_DIM = 512  # VUSFA.feature_dim in vusfa/model.py


def number(value, fmt=".3f"):
    return format(value, fmt) if value is not None and math.isfinite(value) else "—"


def fraction(a, b):
    return f"{a}/{b} ({number(a/b if b else None, '.1%')})"


def vector(values, fmt):
    return " / ".join(number(v, fmt) for v in values)


def read_json(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


class History:
    def __init__(self, window):
        self.recent = deque(maxlen=window)
        self.successes = self.completed = 0

    def add(self, r):
        self.successes += r["successes"]
        self.completed += r["completed_episodes"]
        self.recent.append((r["goal_success_counts"], r["goal_completed_counts"],
                            r["mean_reward"] * r["samples"], r["samples"]))

    def totals(self):
        successes, completed, rewards, samples = zip(*self.recent)
        return ([sum(column) for column in zip(*successes)],
                [sum(column) for column in zip(*completed)], sum(rewards)/sum(samples))


def render(r, config, catalog, history, status):
    wins, ends, reward = history.totals()
    n = r["samples"]
    success, done, actions = r["successes"], r["completed_episodes"], r["action_counts"]
    rewards = r["reward_component_means"]
    sf = r["bounded_sf_metrics"]
    turn = list(r.get("turn_probe", {}).get("rooms", {}).values())
    route, hold = r["route_training"], r["route_holdout"]
    per_update = r["optimizer_steps"]
    reuse = str(r["sample_reuse_min"])
    if r["sample_reuse_max"] != r["sample_reuse_min"]:
        reuse += f"–{r['sample_reuse_max']}"
    sf_loss = r["successor_loss"]
    sf_rms = math.sqrt(sf_loss) if sf_loss is not None and sf_loss >= 0 else None
    window_size = len(history.recent)
    lines = [
        f"━━ {r['timestamp']}　 第 {r['round']}/{r['requested_rounds']} 轮 （{r['round']/r['requested_rounds']:.2%}）"
        f"　累计 {r['total_steps']:,} 环境步　 本轮 {n:,} 步 ━━",
        f"【导航成功/已结束】本轮 {fraction(success, done)}　近 {window_size} 轮 {fraction(sum(wins), sum(ends))}"
        f"　开训至本轮 {fraction(history.successes, history.completed)}",
        f"【奖励】每步 {number(r['mean_reward'], '+.4f')}　近 {window_size} 轮每步 {number(reward, '+.4f')}"
        f"　基础 {number(rewards['base'], '+.4f')}　塑形 {number(rewards['shaping'], '+.4f')}",
        f"【本轮结束与受阻】正确停车 {success}　错误停车 {actions[4]-success}　超时 {r['timeouts']}"
        f"　停车中成功 {fraction(success, actions[4])}　移动受阻/全部环境步 {fraction(r['blocked_moves'], n)}",
        f"【成功回合均值】起点距终点 {number(r['success_start_distance_mean'], '.2f')} m"
        f"　实走 {number(r['success_path_length_mean'], '.2f')} m　长度 {number(r['success_episode_length_mean'], '.1f')} 步",
        "【动作 前/后/左/右/停】实际次数 " + vector(actions, 'd') + "　实际占比 " + vector([a/n for a in actions], '.1%'),
        "  纯策略平均概率 " + vector(r['rollout_pure_action_probs'], '.1%') +
        "　含探索的采样概率 " + vector(r['rollout_behavior_action_probs'], '.1%'),
    ]
    outcomes = r["start_pose_outcomes"]
    conditions = (("near_aligned", "近且对准"), ("near_misaligned", "近未对准"),
                  ("far_aligned", "远且对准"), ("far_misaligned", "远未对准"))
    lines.append("【按起点分组的成功/已结束（近≤1 m，对准≤25°）】" + "　".join(
        label + " " + fraction(outcomes[key]["successes"], outcomes[key]["completed"]) for key, label in conditions))
    lines.extend(room_lines(r, wins, ends, catalog))
    lines.extend([
        f"【PPO】策略熵 {number(r['entropy'], '.4f')}　近似 KL {number(r['approximate_kl'], '.6f')}"
        f"　概率比超出裁剪区间 {number(r['clip_fraction'], '.2%')}　学习率 {number(r['learning_rate'], '.3g')}",
        f"【参数更新】本轮 {per_update} 次　累计 {r['total_optimizer_steps']:,} 次　每条样本复用 "
        f"{reuse} 遍　梯度裁剪 {fraction(r['gradient_clips'], per_update)}"
        f"　裁剪前最大范数 {number(r['max_gradient_norm'], '.2f')} / 阈值 {config['max_grad_norm']:g}",
        f"【损失】联合 {number(r['total_loss'], '.4g')}　策略 {number(r['policy_loss'], '.4g')}"
        f"　价值 {number(r['value_loss'], '.4g')}　SF {number(sf_loss, '.4g')}　路线监督 {number(r['route_loss'], '.4g')}",
        f"【价值估计】采样 n 步目标 MAE {number(r['value_target_mae'], '.4f')}　起点估值 vs 实际折扣回报"
        f" MAE {number(r['completed_discounted_return_mae'], '.4f')}　偏差(估值−回报) "
        f"{number(r['completed_discounted_return_bias'], '+.4f')}　有效回合 {r['completed_discounted_return_count']}",
        f"【短程 SF】向量 RMS 绝对误差 {number(sf_rms, '.4f')}　每维 RMSE "
        f"{number(sf_rms/math.sqrt(SF_DIM) if sf_rms is not None else None, '.4f')}"
        f"　相对 RMS {number(sf['short_relative_rms'], '.2%')}　目标范数 均值/最大 "
        f"{number(sf['target_mean_norm'])}/{number(sf['target_max_norm'])}",
        f"【编码 KL 约束】更新后状态与目标逐维平均 {number(r['post_update_mixed_kl'], '.4f')}"
        f" / 容量 {config['information_capacity']:g}　β {number(r['beta'], '.3e')}"
        f"　按维求和(nat) 目标 {number(r['post_update_goal_kl_nats'], '.2f')} / 状态 {number(r['post_update_state_kl_nats'], '.2f')}",
        f"【末次更新探针】样本上限 {r['diagnostic_probe_limit']}　ω 隐层全部关闭的样本 {number(r['diagnostic_omega_all_closed_last'], '.2%')}",
        "【五个动作输出行】平均裁剪前梯度范数 " + vector(r['action_weight_gradient_l2_preclip_mean'], '.3g') +
        "　平均实际权重变化范数 " + vector(r['action_weight_delta_l2_mean'], '.3g'),
        f"【路线监督】训练题首选正确 {fraction(route['correct'], route['count'])}　留出题首选正确 {fraction(hold['correct'], hold['count'])}",
    ])
    groups = (("far_move","远处平移"), ("far_turn","远处转向"), ("near_turn","近处转向"), ("near_stop","近处停车"))
    lines.append("  留出题分项　" + "　".join(label + " " + fraction(hold['by_group'][key]['correct'], hold['by_group'][key]['count'])
                                        for key, label in groups if key in hold['by_group']))
    if turn:
        pairs = sum(t["pairs"] for t in turn)
        lines.append("【固定方向对照】应左时左高于右 " + fraction(sum(t["need_left_prefers_left_count"] for t in turn), pairs)
                     + "　应右时右高于左 " + fraction(sum(t["need_right_prefers_right_count"] for t in turn), pairs))
        if pairs:
            keys = ("need_left_p_left", "need_left_p_right", "need_right_p_left", "need_right_p_right")
            probs = [sum(t[k]*t["pairs"] for t in turn if t["pairs"])/pairs for k in keys]
            lines.append("  纯策略平均概率　应左时 左/右 " + vector(probs[:2], '.2%') +
                         "　应右时 左/右 " + vector(probs[2:], '.2%'))
    swap = r["goal_swap_probe"]
    lines.append("【固定画面换目标】一对目标均首选正确平移 " + fraction(swap['strict_greedy_correct'], swap['pairs']))
    lines.append(f"【耗时】采样 {r['sampling_seconds']:.1f} s　更新 {r['updating_seconds']:.1f} s"
                 f"　探针与存档前的速度 {r['steps_per_second']:.1f} 步/s")
    if r['round'] == status.get('checkpoint_round') and status.get('last_round_wall_seconds') is not None:
        wall = status['last_round_wall_seconds']
        lines.append(f"  含落盘整轮 {wall:.1f} s　实际吞吐 {number(n/wall if wall else None, '.1f')} 步/s"
                     f"　其中存档 {number(status.get('checkpoint_seconds'), '.1f')} s")
    wave = r.get("collection_wave")
    if wave:
        lines.append(f"【并行采样】四房同时　原生请求四方重叠 {wave['native_four_way_overlap_seconds']:.1f} s"
                     f"　四房采集用时 {wave['wall_seconds']:.1f} s　各房(厨/客/卧/浴) "
                     + vector(wave['collector_seconds'], '.1f') + " s")
    elif r.get("collection_pairs"):
        lines.append("【并行采样】两房一组　各组原生请求重叠 "
                     + vector([p["native_overlap_seconds"] for p in r["collection_pairs"]], '.1f') + " s")
    else:
        lines.append("【采样方式】逐房采集")
    lines.append(f"【训练进程显存峰值】PyTorch 已分配 {r['gpu_peak_allocated_mb']/1024:.2f} GiB"
                 f"　已预留 {r['gpu_peak_reserved_mb']/1024:.2f} GiB")
    if r.get("diagnostic_archive_warning"):
        lines.append("【诊断归档提示】" + str(r['diagnostic_archive_warning']))
    return "\n".join(lines)


def watch(args):
    run = args.run_directory or Path(read_json(ROOT/"runs"/"latest.json")["run_dir"])
    if not run.is_dir():
        raise ValueError(f"找不到运行目录 {run}")
    catalog = read_json(ROOT/"assets"/"catalog.json")
    config = read_json(run/"config.json")
    metrics = run/"metrics.jsonl"
    print(f"四房间二十目标训练看板　{run}\n每轮存档后刷新。成功率按已结束回合汇总。短程 SF 对照采样训练目标，完整路线 SF 误差需要独立评测。", flush=True)
    offset = last = 0
    history = History(args.window)
    session = None
    previous_status = None
    while True:
        status = read_json(run/"status.json")
        phase = status.get("status")
        commit = min(status.get("checkpoint_round", 0), status.get("completed_rounds", 0))
        current_session = (status.get("pid"), status.get("resumed_at"))
        size = metrics.stat().st_size if metrics.exists() else 0
        if commit < last or size < offset or (session is not None and session != current_session):
            offset = last = 0
            history = History(args.window)
            print("运行记录已切换，重新读取已提交轮次。", flush=True)
        session = current_session
        first_to_show = max(1, commit - args.tail + 1) if last == 0 else last + 1
        if last < commit and size > offset:
            with metrics.open("rb") as stream:
                stream.seek(offset)
                while last < commit:
                    raw = stream.readline()
                    if not raw.endswith(b"\n"):
                        break
                    row = json.loads(raw)
                    current = row["round"]
                    if current > commit:
                        break
                    if current != last + 1:
                        raise ValueError(f"轮次记录不连续：预期 {last+1}，读到 {current}。")
                    history.add(row)
                    last = current
                    offset = stream.tell()
                    if last >= first_to_show:
                        print(render(row, config, catalog, history, status), end="\n\n", flush=True)
        if phase != previous_status:
            labels = {"running": "训练中", "initializing": "初始化中", "completed": "训练完成",
                      "failed": "失败", "paused": "已暂停", "interrupted": "已中断"}
            print(f"【存档状态】{labels.get(phase, phase)}　最近存档第 {commit} 轮　PID {status.get('pid','—')}", flush=True)
            if phase in ("failed", "interrupted") and status.get("error"):
                print(f"  {status.get('failure_phase','')}　{status['error']}", flush=True)
            if phase == "paused" and status.get("pause_reason"):
                reason = status["pause_reason"]
                print("  " + str(reason.get("message", reason) if isinstance(reason, dict) else reason), flush=True)
            previous_status = phase
        if args.once or phase in ("completed", "finished", "failed", "interrupted", "paused"):
            if commit and last < commit:
                print(f"第 {commit} 轮的完整指标行尚未读到，已显示至第 {last} 轮。", flush=True)
            break
        time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tail", type=int, default=1)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args()
    if min(args.tail, args.window) < 1:
        parser.error("tail and window must be positive")
    try:
        watch(args)
    except KeyboardInterrupt:
        pass
