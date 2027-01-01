"""Chinese terminal summaries for a completed four-room navigation rollout."""

ROOM_NAMES = {
    "FloorPlan1": "厨房",
    "FloorPlan201": "客厅",
    "FloorPlan301": "卧室",
    "FloorPlan401": "浴室",
}

GOAL_NAMES = {
    "Cabinet": "柜子", "Front window": "窗户正面", "Refrigerator": "冰箱",
    "Storage rack": "置物架", "Stool": "凳子",
    "Armchair": "扶手椅", "Dining table": "餐桌", "Curtains and lamp": "窗帘与灯",
    "Dark sofa": "深色沙发", "Television": "电视",
    "Bed with laptop": "放着笔记本电脑的床", "White door": "白门", "Writing desk": "书桌",
    "Bedroom window": "卧室窗户", "Tall dresser": "高斗柜",
    "Bathtub and curtain": "浴缸与浴帘", "Metal rack": "金属架", "Pedestal sink": "立柱洗手盆",
    "Toilet": "马桶", "White wall shelves": "白色壁架",
}


def _fraction(success, completed):
    rate = f"{success/completed:.1%}" if completed else "—"
    return f"{success}/{completed}({rate})"


def room_lines(row, window_goal_success, window_goal_completed, catalog):
    """Return one room block per scene, aggregating window rates from episode counts."""
    lines = []
    scenes = catalog["room_order"]
    if len(window_goal_success) != len(window_goal_completed):
        raise ValueError("Window goal count vectors have different lengths")
    offset = 0
    for scene in scenes:
        metrics = row["room_metrics"][scene]
        targets = catalog["rooms"][scene]["targets"]
        end = offset + len(targets)
        recent_success = window_goal_success[offset:end]
        recent_done = window_goal_completed[offset:end]
        if len(recent_done) != len(targets):
            raise ValueError(f"Missing window goal counts for {scene}")
        current_success = metrics["goal_success_counts"]
        current_done = metrics["goal_completed_counts"]
        if len(current_done) != len(targets) or len(current_success) != len(targets):
            raise ValueError(f"Recorded goals and target catalog disagree for {scene}")
        action_counts = metrics["action_counts"]
        action_total = sum(action_counts)
        actions = "/".join(f"{a/action_total:.1%}" if action_total else "—" for a in action_counts)
        label = ROOM_NAMES.get(scene,scene)
        lines.append(f"【{label} {scene}】成功/已结束 本轮 {_fraction(sum(current_success),sum(current_done))}"
                     f"  窗口 {_fraction(sum(recent_success),sum(recent_done))}"
                     f"  每步奖励 {metrics['mean_reward']:+.4f}  前/后/左/右/停 {actions}")
        for caption, successes, completed in (
            ("本轮目标", current_success, current_done), ("窗口目标", recent_success, recent_done)
        ):
            items = [f"{GOAL_NAMES.get(t['label'], t['label'])} {_fraction(s, c)}"
                     for t,s,c in zip(targets,successes,completed)]
            lines.append(f"  {caption}  " + "  ".join(items))
        probes = []
        turn = row.get("turn_probe", {}).get("rooms", {}).get(scene)
        if turn:
            probes.append("左/右两侧均首选正确 " +
                          _fraction(turn["five_way_strict_pair_count"],turn["pairs"]))
            probes.append("已对准首选停车 " +
                          _fraction(turn["aligned_stop_top_count"],turn["aligned_stop_views"]))
        swap = row.get("goal_swap_probe", {}).get("rooms", {}).get(scene)
        if swap:
            probes.append("换目标前/后均首选正确 " +
                          _fraction(swap["strict_greedy_correct"],swap["pairs"]))
        if probes:
            lines.append("  固定画面探针  " + "  ".join(probes))
        offset = end
    if offset != len(window_goal_completed):
        raise ValueError("Extra goal counts outside the target catalog")
    return lines
