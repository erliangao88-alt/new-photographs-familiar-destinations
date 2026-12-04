"""All five FloorPlan1 targets are available on every episode reset."""


class AllKitchenGoals:
    """Expose a constant target pool through the trainer's goal protocol."""

    mode = 'all_goals'
    stage = 0
    active_goal_indices = (0, 1, 2, 3, 4)

    def __init__(self, settings):
        if settings != {'mode': self.mode}:
            raise ValueError("Expected goal_curriculum={'mode': 'all_goals'}")
        self.completed_rounds = 0

    def state_dict(self):
        return dict(version=1, mode=self.mode, active_goal_indices=list(self.active_goal_indices),
                    completed_rounds=self.completed_rounds)

    def load_state_dict(self, state):
        rounds = state.get('completed_rounds')
        if (state.get('version') != 1 or state.get('mode') != self.mode
                or state.get('active_goal_indices') != list(self.active_goal_indices)
                or type(rounds) is not int or rounds < 0):
            raise ValueError('Incompatible five-target kitchen checkpoint')
        self.completed_rounds = rounds

    def observe(self, row, episodes):
        number = row['round']
        if type(number) is not int or number != self.completed_rounds + 1:
            raise ValueError('Expected the next consecutive completed training round')
        active = self.active_goal_indices
        transitions = row['goal_transition_counts']
        if len(transitions) != len(active) or sum(transitions) != row['samples']:
            raise ValueError('Expected one kitchen goal for every sampled transition')

        per_goal = {g: dict(transitions=transitions[g], completed=row['goal_completed_counts'][g],
                            successes=row['goal_success_counts'][g], far_completed=0,
                            far_successes=0, turn_pairs=0, turn_pairs_correct=0) for g in active}
        for case in row['turn_probe']['cases']:
            stats = per_goal[case['goal_index']]
            stats['turn_pairs'] += 1
            stats['turn_pairs_correct'] += int(
                case['need_left_p_left'] > case['need_left_p_right']
                and case['need_right_p_right'] > case['need_right_p_left'])
        for episode in episodes:
            stats = per_goal[episode['goal_index']]
            distance = episode['start_distance_m']
            if distance is not None and distance > 1.0:
                stats['far_completed'] += 1
                stats['far_successes'] += int(episode['success'])
        for stats in per_goal.values():
            far, pairs = stats['far_completed'], stats['turn_pairs']
            stats['far_success_rate'] = stats['far_successes'] / far if far else None
            stats['turn_pair_rate'] = stats['turn_pairs_correct'] / pairs if pairs else None
        swap = row['goal_swap_probe']
        self.completed_rounds = number
        return {'goal_curriculum': dict(
            mode=self.mode, stage=1, next_stage=1, stage_start_round=1, promoted=False,
            active_goal_indices=list(active), next_active_goal_indices=list(active),
            per_goal={str(g): per_goal[g] for g in active},
            goal_swap_pairs=swap['pairs'], goal_swap_strict_rate=swap['strict_greedy_correct_rate'])}
