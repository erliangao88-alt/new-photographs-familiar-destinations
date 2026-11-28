"""Kitchen multi-goal PPO. Explicit 'train' starts a run; 'check' only inspects settings."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace, FunctionType
from unittest.mock import patch
from vusfa.environment import WINDOW_CATALOG, WINDOW_GOAL_POSE_INDICES
from vusfa.train import validate_config as baseline_validate_config

ADDON = Path(__file__).resolve().parent
PROJECT = ADDON.parents[1]
CONFIG = ADDON / 'config.json'
RUNS = ADDON / 'runs'


def read_config(path=CONFIG):
    return json.loads(path.read_text(encoding='utf-8'))


def validate(cfg):
    from vusfa import goal_curriculum
    from .multigoal import AllKitchenGoals

    if cfg.get('goal_catalog') != WINDOW_CATALOG:
        raise ValueError(f'This kitchen experiment requires the {WINDOW_CATALOG} catalog')
    if cfg['kl_scope'] != 'state_and_goal' or cfg['kl_reduction'] != 'sample_and_latent_mean':
        raise ValueError('Expected the state-and-goal per-coordinate source-6 constraint')
    if cfg['information_capacity'] != .2 or cfg['dual_learning_rate'] != 1e-6:
        raise ValueError('Expected source-6 capacity 0.2 and dual step 1e-6')
    if cfg['gamma'] != .958 or type(cfg['training_rounds']) is not int or cfg['training_rounds'] < 1:
        raise ValueError('Invalid kitchen discount or training budget')
    AllKitchenGoals(cfg['goal_curriculum'])
    # The base validator contains two equality checks specific to its goal-only
    # learner. Validate every common rule on a copy; the actual learner receives cfg.
    common = dict(cfg, kl_scope='goal', kl_reduction='latent_sum_batch_mean')
    with patch.object(goal_curriculum, 'GoalCurriculum', AllKitchenGoals):
        baseline_validate_config(common)


def run_at(cfg, root, *, device, run_name=None, resume=None, verify=False):
    from vusfa import train, ppo, goal_curriculum, update_diagnostics, action_pairs
    from vusfa.env.nativebridge import thor_env
    from .multigoal import AllKitchenGoals
    from .source6_kl import Source6PPO, Source6Diagnostics

    validate(cfg)
    root = root.resolve()
    if resume:
        resume = resume.resolve(strict=True)
        output = resume.parent
        if resume.name not in ('latest.pt', 'previous.pt') or output.parent != root / 'runs':
            raise ValueError('Expected a recoverable checkpoint inside this experiment')
        if read_config(output/'config.json') != cfg:
            raise ValueError('Resume must use the configuration saved with this experiment')
    else:
        run_name = run_name or datetime.now().strftime('Kitchen5_Window1218_%Y%m%d_%H%M%S_%f')
        if Path(run_name).name != run_name or run_name in ('', '.', '..', 'latest.json') or ':' in run_name:
            raise ValueError('Expected a new local run directory name')
        output = root/'runs'/run_name
        if output.exists() or output.resolve() != output:
            raise FileExistsError(output)

    # The baseline runner imports its components at run time. All replacements
    # below are scoped to this private process and are released even on failure.
    # Redirection only changes where the native bridge puts its worker log.
    start = thor_env.ThorImageGoalEnv._start
    private_start = FunctionType(start.__code__, dict(start.__globals__, HERE=output),
                                 start.__name__, start.__defaults__, start.__closure__)

    def console(*args, **kwargs):
        if args and isinstance(args[0], str):
            args = (args[0].replace('目标KL=', '本轮更新中状态与目标逐维平均KL='), *args[1:])
        print(*args, **kwargs)

    with tempfile.TemporaryDirectory(prefix='kitchen5_config_') as tmp, ExitStack() as stack:
        config_path = Path(tmp)/'config.json'
        config_path.write_text(json.dumps(cfg), encoding='utf-8')
        if cfg.get('direction_objective') == 'route_set':
            from .route_teacher import RouteSampler
            stack.enter_context(patch.object(action_pairs, 'ActionPairSampler', RouteSampler))
        for obj, key, value in (
            (train, 'ROOT', root), (train, 'validate_config', validate),
            (ppo, 'PPO', Source6PPO), (goal_curriculum, 'GoalCurriculum', AllKitchenGoals),
            (update_diagnostics, 'UpdateDiagnostics', Source6Diagnostics),
            (thor_env.ThorImageGoalEnv, '_start', private_start),
        ):
            stack.enter_context(patch.object(obj, key, value))
        stack.enter_context(patch.object(train, 'print', console, create=True))
        train.run(SimpleNamespace(config=config_path, rounds=cfg['training_rounds'], device=device,
                                  resume=resume, run_name=run_name, verify=verify))
    return output


def smoke(cfg, device='cpu'):
    # Exercise the real native kitchen, frozen vision, both auxiliary losses,
    # diagnostics, two PPO rounds and optimizer/weight checkpoint verification.
    cfg = dict(cfg, training_rounds=2, lanes=32, minibatch_size=64, microbatch_size=32,
               vision_batch_size=16, policy_forward_batch_size=32, torch_cpu_threads=2,
               action_pair_count_per_round=16, diagnostic_archive_max_gib=1)
    with tempfile.TemporaryDirectory(prefix='vusfa_kitchen5_smoke_') as tmp:
        output = run_at(cfg, Path(tmp), device=device, run_name='native_smoke', verify=True)
        status = read_config(output/'status.json')
        rows = [json.loads(l) for l in (output/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
        if (status['status'] != 'completed' or status['completed_rounds'] != 2 or len(rows) != 2
                or not (output/'previous.pt').is_file()):
            raise RuntimeError(f'Smoke checkpoints did not commit correctly: {status}')
        if cfg.get('dynamic_route_enabled'):
            import torch
            snapshot = torch.load(output/'latest.pt', map_location='cpu', weights_only=True, mmap=True)
            if 'route_geometry' not in snapshot:
                raise RuntimeError('Missing dynamic route geometry for resume')
            record = torch.load(output/'replay/round_00002.rollout.pt', map_location='cpu', weights_only=True, mmap=True)
            examples = record['route_supervision']
            if (len(examples['state']) != cfg['action_pair_count_per_round'] or
                    not bool((examples['optimal'] & examples['comparison']).any(dim=1).all())):
                raise RuntimeError('Stored route examples are incomplete')
            del snapshot, record, examples
        for row in rows:
            expected = (row['post_update_goal_kl_nats'] + row['post_update_state_kl_nats']) / 1024
            if abs(row['post_update_mixed_kl'] - expected) > max(1e-5, abs(expected)*1e-5):
                raise RuntimeError('Mixed constraint does not match its two logged components')
            if (row['active_goal_indices'] != list(range(5)) or min(row['goal_transition_counts']) < 1
                    or row['goal_swap_probe']['pairs'] < 1 or row['optimizer_steps'] != row['dual_updates']
                    or row['sample_reuse_min'] != cfg['ppo_epochs']
                    or row['sample_reuse_max'] != cfg['ppo_epochs']):
                raise RuntimeError('Multi-goal sampling, comparisons, or dual updates did not run')
            if cfg.get('goal_allocation') == 'fixed_balanced_lanes':
                q, r = divmod(cfg['lanes'], 5)
                expected_steps = sorted([(q + (i < r)) * cfg['rollout_steps'] for i in range(5)])
                if sorted(row['goal_transition_counts']) != expected_steps:
                    raise RuntimeError('Per-goal step totals disagree with the fixed lane allocation')
            if cfg.get('dynamic_route_enabled'):
                dynamic = row['action_pair_provenance']['dynamic_route']
                if dynamic['selected'] != dynamic['full'] + dynamic['partial']:
                    raise RuntimeError('Dynamic route samples do not match their label types')
            if cfg.get('sf_scale_mode') == 'bounded_v1':
                sf = row['bounded_sf_metrics']
                if (not 0 <= sf['phi_max_norm'] <= 1.00001 or
                        not 0 <= sf['target_max_norm'] <= 1 / (1-cfg['gamma']) + 1e-4):
                    raise RuntimeError('Recorded SF features exceed their configured units')
            for cohort in ('route_training', 'route_holdout'):
                if any(row[cohort]['by_group'][key]['count'] < 1 for key in
                       ('far_move', 'far_turn', 'near_turn', 'near_stop')):
                    raise RuntimeError(f'Missing walk, turn or STOP examples in {cohort}')
            if row['route_training']['count'] != cfg['action_pair_count_per_round']:
                raise RuntimeError('Route sample coverage disagrees with configured budget')
        roundtrip = read_config(output/'validation.json')
        for key in ('weights_changed', 'frozen_resnet_unchanged', 'checkpoint_roundtrip_exact',
                    'learner_clock_roundtrip_exact'):
            if not roundtrip.get(key):
                raise RuntimeError(f'Smoke verification failed: {key}')
        print(json.dumps(dict(rounds=len(rows), samples=sum(r['samples'] for r in rows),
                              optimizer_steps=sum(r['optimizer_steps'] for r in rows),
                              final_goal_steps=rows[-1]['goal_transition_counts'],
                              mixed_kl=rows[-1]['post_update_mixed_kl'],
                              goal_swap_probe_pairs=rows[-1]['goal_swap_probe']['pairs'],
                              route_holdout=rows[-1]['route_holdout']['by_group'],
                              checkpoint_verified=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    sub.add_parser('check', help='Check production settings without launching the simulator')
    smoke_parser = sub.add_parser('smoke', help='Two small native rounds in a temporary directory')
    smoke_parser.add_argument('--device', choices=('cuda','cpu'), default='cpu')
    start = sub.add_parser('train', help='Start the kitchen experiment with the configured training budget')
    start.add_argument('--resume', type=Path, help='A latest.pt or previous.pt from this experiment')
    start.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    args = parser.parse_args()
    # Also passed to the separately spawned native bridge worker.
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    cfg = read_config()
    vision_path = Path(os.environ.get('VUSFA_VISION_WEIGHTS', PROJECT / cfg['vision_weights'])).expanduser()
    cfg['vision_weights'] = str(vision_path.resolve(strict=True))
    if args.command is None or args.command == 'check':
        validate(cfg)
        from vusfa.environment import verify_assets
        verify_assets(cfg['goal_catalog'])
        print(json.dumps(dict(scene=cfg['scene'], goals=list(range(5)), gamma=cfg['gamma'],
                              goal_catalog=cfg['goal_catalog'], goal_pose_indices=WINDOW_GOAL_POSE_INDICES,
                              rounds=cfg['training_rounds'], lanes=cfg['lanes'],
                              samples_per_round=cfg['lanes']*cfg['rollout_steps'],
                              total_steps=cfg['lanes']*cfg['rollout_steps']*cfg['training_rounds'],
                              kl_scope=cfg['kl_scope'], kl_reduction=cfg['kl_reduction'],
                    capacity=cfg['information_capacity'], dual_step=cfg['dual_learning_rate'],
                    direction_objective=cfg.get('direction_objective'),
                    dynamic_route_enabled=cfg.get('dynamic_route_enabled', False),
                    goal_allocation=cfg.get('goal_allocation', 'uniform_per_episode'),
                    sf_scale_mode=cfg.get('sf_scale_mode'),
                    learning_rate=cfg['learning_rate'],
                    non_stop_exploration_epsilon=cfg.get('non_stop_exploration_epsilon', 0.0),
                              runs=str(RUNS))))
    elif args.command == 'smoke':
        smoke(cfg, args.device)
    else:
        if args.resume:
            cp = args.resume.resolve(strict=True)
            if cp.parent.parent != RUNS or cp.name not in ('previous.pt','latest.pt'):
                parser.error('Use a checkpoint in this kitchen experiment directory')
            cfg = read_config(cp.parent/'config.json')
        run_at(cfg, ADDON, device=args.device, resume=args.resume)


if __name__ == '__main__':
    main()

