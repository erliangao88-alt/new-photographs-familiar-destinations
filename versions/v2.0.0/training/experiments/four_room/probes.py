from vusfa.direction_monitor import TurnDirectionMonitor
from vusfa.goal_swap_monitor import GoalSwapMonitor


class TurnProbes:
    def __init__(self, rooms, vision, **options):
        self.probes = {s: TurnDirectionMonitor(room, vision, **options)
                       for s, room in rooms.rooms.items()}

    def measure(self, model, previous_metrics, **kwargs):
        previous = (previous_metrics or {}).get('turn_probe', {}).get('rooms', {})
        by_room, cases = {}, []
        for i, (scene, probe) in enumerate(self.probes.items()):
            prior = {'turn_probe': previous[scene]} if scene in previous else None
            result = probe.measure(model, prior)['turn_probe']
            by_room[scene] = result
            for case in result['cases']:
                cases.append(dict(case, scene=scene, goal_index=i*5+case['goal_index']))
        return {'turn_probe': {'rooms': by_room, 'cases': cases, 'pairs':len(cases)}}


class SwapProbes:
    def __init__(self, rooms, vision, cfg):
        self.probes = {s: GoalSwapMonitor(room, vision, cfg) for s, room in rooms.rooms.items()}

    def measure(self, model, active_goals):
        by_room = {}
        for s, probe in self.probes.items():
            # Some layouts have no certified forward/backward opposition at a held-out cell.
            by_room[s] = probe.measure(model, range(5) if probe.cases else ())['goal_swap_probe']
        total = sum(r['pairs'] for r in by_room.values())
        correct = sum(r['strict_greedy_correct'] for r in by_room.values())
        return {'goal_swap_probe':dict(rooms=by_room, pairs=total, strict_greedy_correct=correct,
                                       strict_greedy_correct_rate=correct/total if total else None)}
