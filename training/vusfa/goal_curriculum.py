"""Single-room target selection for fixed-goal and progressive training."""
import math


class GoalCurriculum:
    """Observe completed on-policy episodes and fixed probes after each full round."""
    stage_sizes = (1, 2, 5)

    def __init__(self, settings):
        self.mode = settings.get('mode', 'progressive')
        self.stage = self.streak = self.completed_rounds = 0
        self.stage_start_round = 1
        if self.mode == 'fixed':
            if set(settings) != {'mode', 'goal_index'}:
                raise ValueError('Fixed-goal settings require only mode and goal_index')
            goal = settings['goal_index']
            if type(goal) is not int or not 0 <= goal < 5:
                raise ValueError('Fixed goal_index must be one of the five global goal indices')
            self.order = (goal,)
            self.settings = dict(settings)
            return
        if self.mode != 'progressive':
            raise ValueError(f'Unknown goal selection mode: {self.mode!r}')
        settings = dict(turn_min_pairs_per_goal=9, swap_min_pairs=8) | settings
        order = tuple(settings['goal_order'])
        if len(order) != 5 or any(type(g) is not int for g in order) or set(order) != set(range(5)):
            raise ValueError('goal_order must be a permutation of the five global goal indices')
        for key in ('consecutive_rounds', 'far_min_completed_per_goal', 'turn_min_pairs_per_goal',
                    'swap_min_pairs'):
            if type(settings[key]) is not int or settings[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ('turn_pair_min_rate', 'far_success_min_rate', 'swap_min_rate'):
            if type(settings[key]) not in (int, float) or not 0 < settings[key] <= 1:
                raise ValueError(f'{key} must be in (0,1]')
        distance = settings['far_start_min_m']
        if type(distance) not in (int, float) or not math.isfinite(distance) or distance < 0:
            raise ValueError('far_start_min_m must be a finite nonnegative distance')
        self.order = order
        self.settings = dict(settings)

    @property
    def active_goal_indices(self):
        return self.order[:self.stage_sizes[self.stage]]

    def state_dict(self):
        if self.mode == 'fixed':
            return dict(version=2, mode=self.mode, goal_index=self.order[0], stage=0,
                        completed_rounds=self.completed_rounds)
        return dict(version=1, goal_order=list(self.order), stage=self.stage,
                    streak=self.streak, completed_rounds=self.completed_rounds,
                    stage_start_round=self.stage_start_round)

    def load_state_dict(self, state):
        if self.mode == 'fixed':
            count = state.get('completed_rounds')
            goal = state.get('goal_index')
            stage = state.get('stage')
            if (state.get('version') != 2 or state.get('mode') != 'fixed'
                    or type(goal) is not int or goal != self.order[0]
                    or type(stage) is not int or stage != 0
                    or type(count) is not int or count < 0):
                raise ValueError('Fixed-goal checkpoint must retain its target and round count')
            self.completed_rounds = count
            return
        if state['version'] != 1 or tuple(state['goal_order']) != self.order:
            raise ValueError('Curriculum checkpoint does not match the configured goal order')
        stage, streak, completed, start = (state[k] for k in
                                            ('stage', 'streak', 'completed_rounds', 'stage_start_round'))
        need = self.settings['consecutive_rounds']
        if (any(type(n) is not int for n in (stage, streak, completed, start))
                or not 0 <= stage < len(self.stage_sizes) or not 1 <= start <= completed + 1
                or not 0 <= streak < need or streak > completed - start + 1
                or (stage == 0 and start != 1) or start < 1 + stage * need
                or (stage == len(self.stage_sizes) - 1 and streak != 0)):
            raise ValueError('Invalid curriculum checkpoint progress')
        self.stage, self.streak, self.completed_rounds, self.stage_start_round = stage, streak, completed, start

    def observe(self, row, episodes):
        """Commit one evidence round. A promotion first affects the next rollout."""
        number = row['round']
        if type(number) is not int or number != self.completed_rounds + 1:
            raise ValueError('Curriculum must observe each completed round exactly once, in order')
        cfg, active = self.settings, self.active_goal_indices
        counts = {g: dict(turn_pairs=0, turn_pairs_correct=0, far_completed=0, far_successes=0)
                  for g in active}
        if self.mode == 'fixed':
            cases = (row.get('turn_probe') or {}).get('cases', ())
        else:
            cases = row['turn_probe']['cases']
        for case in cases:
            g = case['goal_index']
            if g in counts:
                counts[g]['turn_pairs'] += 1
                correct = (case['need_left_p_left'] > case['need_left_p_right']
                           and case['need_right_p_right'] > case['need_right_p_left'])
                counts[g]['turn_pairs_correct'] += int(correct)
        for episode in episodes:
            g = episode['goal_index']
            if g not in counts:
                raise ValueError('Completed episode has a goal outside the active stage')
            distance = episode['start_distance_m']
            if distance is not None and math.isfinite(distance) and distance > cfg.get('far_start_min_m', 1.):
                counts[g]['far_completed'] += 1
                counts[g]['far_successes'] += int(episode['success'])
        for stats in counts.values():
            total, far = stats['turn_pairs'], stats['far_completed']
            stats['turn_pair_rate'] = stats['turn_pairs_correct'] / total if total else None
            stats['far_success_rate'] = stats['far_successes'] / far if far else None
            if self.mode != 'fixed':
                stats['qualified'] = (total >= cfg['turn_min_pairs_per_goal']
                                      and stats['turn_pair_rate'] >= cfg['turn_pair_min_rate']
                                      and far >= cfg['far_min_completed_per_goal']
                                      and stats['far_success_rate'] >= cfg['far_success_min_rate'])

        per_goal = {str(g): stats for g, stats in counts.items()}
        if self.mode == 'fixed':
            self.completed_rounds = number
            metrics = dict(mode='fixed', stage=1, next_stage=1, stage_start_round=1,
                           active_goal_indices=list(active), next_active_goal_indices=list(active),
                           qualified=None, promoted=False, qualifying_streak=0, required_streak=None,
                           per_goal=per_goal, goal_swap_pairs=0, goal_swap_strict_rate=None)
            return {'goal_curriculum': metrics}

        swap = row.get('goal_swap_probe') or {}
        swap_pairs, swap_rate = swap.get('pairs', 0), swap.get('strict_greedy_correct_rate')
        eligible = self.stage < len(self.stage_sizes) - 1
        qualified = all(stats['qualified'] for stats in counts.values()) if eligible else None
        if self.stage == 1:
            qualified = (qualified and swap_pairs >= cfg['swap_min_pairs'] and swap_rate is not None
                         and swap_rate >= cfg['swap_min_rate'])
        new_streak = self.streak + 1 if qualified else 0
        promoted = new_streak >= cfg['consecutive_rounds']
        metrics = dict(stage=self.stage + 1, active_goal_indices=list(active),
                       stage_start_round=self.stage_start_round, qualified=qualified,
                       qualifying_streak=new_streak, required_streak=cfg['consecutive_rounds'],
                       promoted=promoted, per_goal=per_goal,
                       goal_swap_pairs=swap_pairs, goal_swap_strict_rate=swap_rate)
        if promoted:
            self.stage += 1
            self.stage_start_round = number + 1
        self.completed_rounds = number
        self.streak = 0 if promoted else new_streak
        metrics.update(next_stage=self.stage + 1, next_active_goal_indices=list(self.active_goal_indices))
        return {'goal_curriculum': metrics}
