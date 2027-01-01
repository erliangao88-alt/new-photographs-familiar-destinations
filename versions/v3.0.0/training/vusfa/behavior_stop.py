"""Detect persistent action saturation in committed whole-round navigation metrics."""
from collections import deque
import json

from .environment import ACTION_NAMES


REQUIRED_ROUNDS = 3
STOP_INDEX = ACTION_NAMES.index('STOP')


def committed_behavior_window(metrics_path, completed_rounds):
    """Restore up to three rounds, ignoring any tail beyond the checkpoint."""
    window = deque(maxlen=REQUIRED_ROUNDS)
    if completed_rounds == 0:
        return window
    if completed_rounds < 0:
        raise ValueError('Negative number of committed rounds')
    with metrics_path.open(encoding='utf-8') as handle:
        for expected_round in range(1, completed_rounds + 1):
            line = handle.readline()
            if not line:
                raise ValueError(f'Missing committed navigation metrics for round {expected_round}')
            row = json.loads(line)
            if row['round'] != expected_round:
                raise ValueError(f'Expected navigation metrics for round {expected_round}')
            window.append(row)
    return window


def _dominant_action_on_failure(row):
    counts = row['action_counts']
    samples = row['samples']
    if (len(counts) != len(ACTION_NAMES) or samples <= 0 or sum(counts) != samples
            or any(type(count) is not int or count < 0 for count in counts)):
        raise ValueError(f"Invalid action counts for round {row['round']}")
    if row['successes'] != 0 or counts[STOP_INDEX] != 0:
        return None
    dominant = max(range(len(counts)), key=counts.__getitem__)
    # Strictly greater than 99.9%, including when the boundary is exactly attainable.
    return dominant if counts[dominant] * 1000 > samples * 999 else None


def behavior_stop_streak(window):
    """Number (0..3) of trailing consecutive failed rounds with the same dominant action."""
    recent = list(window)[-REQUIRED_ROUNDS:]
    if not recent:
        return 0
    dominant = _dominant_action_on_failure(recent[-1])
    if dominant is None:
        return 0
    streak = 1
    for newer, older in zip(reversed(recent[1:]), reversed(recent[:-1])):
        if older['round'] + 1 != newer['round'] or _dominant_action_on_failure(older) != dominant:
            break
        streak += 1
    return streak


def behavior_pause_reason(window):
    """Return serializable evidence for the pause, or None when training should continue."""
    recent = list(window)[-REQUIRED_ROUNDS:]
    if behavior_stop_streak(recent) < REQUIRED_ROUNDS:
        return None
    action = _dominant_action_on_failure(recent[-1])
    first, last = recent[0]['round'], recent[-1]['round']
    return dict(code='persistent_single_action_without_stop_or_success',
                first_round=first, last_round=last, action_index=action, action_name=ACTION_NAMES[action],
                action_fractions=[row['action_counts'][action] / row['samples'] for row in recent],
                successes=0, stop_count=0,
                message=(f'第{first}至{last}轮的 {ACTION_NAMES[action]} 动作占比均超过99.9%，'
                         '连续三轮零成功、零停车，训练已暂停。'))
