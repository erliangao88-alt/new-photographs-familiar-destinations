"""Compare frozen policies on the same starts and random draws, independently of training."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .direction_monitor import _anchor_pairs
from .environment import make_room
from .model import VUSFAModel
from .rollout import FrozenFeatureCache, masked_distribution
from .vision import FrozenResNet50


def evaluation_starts(room, goal, trials, rng, *, reserved_only=False):
    reserved = {case['left_node'] // 24 for case in _anchor_pairs(room)}
    goal_yaw = int(room.goal_pose_indices[goal]) % 24
    groups = {k: [] for k in ('near_aligned', 'near_misaligned', 'far_aligned', 'far_misaligned')}
    for cell in room._eligible[goal]:
        near = room._base_distances[cell, goal] <= 1.
        if (near or reserved_only) and cell not in reserved:
            continue
        for yaw in range(24):
            error = abs((15 * (yaw - goal_yaw) + 180) % 360 - 180)
            name = ('near_' if near else 'far_') + ('aligned' if error <= 25 else 'misaligned')
            groups[name].append(cell * 24 + yaw)
    tasks = []
    for name, nodes in groups.items():
        if not nodes:
            raise ValueError(f'No eligible evaluation starts for {name}')
        selected = []
        while len(selected) < trials:
            selected.extend(rng.permutation(nodes).tolist())
        tasks.extend((name, n) for n in selected[:trials])
    return tasks


@torch.inference_mode()
def evaluate(checkpoint, trials=32, seed=190152, device='cuda', *, greedy=False, measure_sf=False):
    if trials < 1:
        raise ValueError("trials must be positive")
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
    cfg = saved['config']
    multi = cfg['goal_curriculum'].get('mode') == 'all_goals'
    goals = tuple(range(5)) if multi else (cfg['goal_curriculum']['goal_index'],)
    model = VUSFAModel(cfg).to(device).eval()
    model.load_state_dict(saved['model'])
    vision = FrozenResNet50(Path(__file__).resolve().parents[1] / cfg['vision_weights']).to(device).eval()
    room = make_room(dict(cfg, lanes=4 * trials * len(goals)), device)
    try:
        rng = np.random.default_rng(seed)
        tasks = [(goal, group, node) for goal in goals
                 for group, node in evaluation_starts(room, goal, trials, rng, reserved_only=multi)]
        draws = rng.random((room.max_steps, len(tasks)))
        room.set_active_goals(goals)
        room.reset(start_indices=[node for _, _, node in tasks],
                   goal_indices=[goal for goal, _, _ in tasks], render=False)
        features = FrozenFeatureCache(room, vision, min(cfg['vision_batch_size'], 128), cfg['feature_cache_size'])
        goal_images = features.get(room.goal_pose_indices).reshape(-1, 1, 2048)
        cases = [dict(goal=goal, group=name, start_node=node, turns=0) for goal, name, node in tasks]
        if measure_sf:
            prediction = torch.zeros((len(tasks), model.feature_dim), device=device)
            observed = torch.zeros_like(prediction)
        for t in range(room.max_steps):
            lanes = room.active.nonzero().flatten()
            if not len(lanes):
                break
            state = features.get(room.history_pose_indices[lanes])
            target = goal_images[room.goal_indices[lanes]].expand(-1, 4, -1)
            # The goal noise is used only by the value branch. The deployed policy is pure.
            output = model(state, target, epsilon=state.new_zeros((len(lanes), 512)))
            if measure_sf and t == 0:
                prediction[lanes] = output['psi']
            prob = masked_distribution(output['logits'], room.allowed[lanes]).probs.double()
            cdf = prob.cumsum(1) / prob.sum(1, keepdim=True)
            ordinals = lanes.cpu().tolist()
            u = torch.as_tensor(draws[t, ordinals], device=device)
            actions = prob.argmax(1) if greedy else (u[:, None] >= cdf).sum(1).clamp_max(4)
            _, done, timeout, _ = room.step(actions, lanes)
            if measure_sf:
                next_state = features.get(room.history_pose_indices[lanes])
                next_mean, _ = model.encode(next_state)
                observed[lanes] += (cfg['gamma'] ** t) * model.immediate_features(next_mean)
            for i, (lane, action) in enumerate(zip(ordinals, actions.tolist())):
                cases[lane]['turns'] += int(action in (2, 3))
                if done[i] or timeout[i]:
                    cases[lane].update(steps=t+1, success=bool(room.last_success[lane]),
                                       timeout=bool(timeout[i]))
            if (t + 1) % 16 == 0 and hasattr(room, 'begin_wave'):
                room.begin_wave()
        if not all('success' in case for case in cases):
            raise RuntimeError('Incomplete evaluation')
        def summarize(rows):
            return dict(trials=len(rows), unique_starts=len({r['start_node'] for r in rows}),
                        successes=sum(r['success'] for r in rows), timeouts=sum(r['timeout'] for r in rows))
        groups = sorted({c['group'] for c in cases})
        summaries = {name: summarize([c for c in cases if c['group'] == name]) for name in groups}
        result = dict(protocol=('multigoal_aux_heldout_starts_pure_policy_v1' if multi
                                else 'fixed_starts_pure_policy_v1'), seed=seed, greedy=greedy,
                      round=saved['round'], steps=saved['environment_steps'], by_group=summaries, cases=cases)
        if measure_sf:
            # A sampled realization of the frozen policy; timeout only measures its observed prefix.
            error = (prediction - observed).norm(dim=-1).cpu().tolist()
            magnitude = observed.norm(dim=-1).cpu().tolist()
            cosine = torch.nn.functional.cosine_similarity(prediction, observed, dim=-1).cpu().tolist()
            for i, case in enumerate(cases):
                case['observed_sf_norm'] = magnitude[i]
                case['sf_l2_error'] = error[i]
                case['sf_relative_error'] = error[i] / magnitude[i] if magnitude[i] > 1e-8 else None
                case['sf_cosine'] = cosine[i] if magnitude[i] > 1e-8 and prediction[i].norm() > 1e-8 else None
            result['sf_by_ending'] = {}
            for name, flag in (('terminal', False), ('timeout_prefix', True)):
                subset = [case for case in cases if case['timeout'] == flag]
                stats = {'count': len(subset)}
                for key in ('sf_l2_error', 'sf_relative_error', 'sf_cosine'):
                    values = [c[key] for c in subset if c[key] is not None]
                    stats[key] = float(np.mean(values)) if values else None
                result['sf_by_ending'][name] = stats
        if multi:
            result['by_goal'] = {goal: {name: summarize([c for c in cases if c['goal'] == goal
                                                         and c['group'] == name]) for name in groups}
                                 for goal in goals}
        else:
            result['goal'] = goals[0]
        return result
    finally:
        room.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--trials', type=int, default=32, help='Routes per goal and start stratum')
    parser.add_argument('--greedy', action='store_true', help='Choose the pure policy maximum instead of sampling it')
    parser.add_argument('--sf', action='store_true', help='Compare starting psi with observed discounted route features')
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = evaluate(args.checkpoint, device=args.device, trials=args.trials, greedy=args.greedy, measure_sf=args.sf)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(result['by_group'])
