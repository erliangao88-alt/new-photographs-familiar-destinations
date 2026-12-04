"""Finite, explicitly requested training runs; importing this module starts nothing."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def bounded_sf_metrics(batch, successor_loss):
    """Target norms and short-horizon relative RMS over the equal-reuse PPO passes."""
    phi = batch['next_phi'].float().norm(dim=-1)
    target = batch['sf_returns'].float().norm(dim=-1)
    phi_mean, phi_max, target_mean, target_max, power = torch.stack((
        phi.mean(), phi.max(), target.mean(), target.max(), target.square().mean())).tolist()
    return dict(phi_mean_norm=phi_mean, phi_max_norm=phi_max,
                target_mean_norm=target_mean, target_max_norm=target_max,
                short_relative_rms=math.sqrt(successor_loss / power) if power > 0 else None)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    if os.name == 'nt' and path.name == 'status.json':
        # A Windows reader can briefly deny replacement while it has the status file open.
        for delay in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
            try:
                temporary.replace(path)
                return
            except PermissionError as error:
                if error.winerror not in (5, 32, 33):
                    raise
                time.sleep(delay)
    temporary.replace(path)


def tensor_digest(module):
    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_config(cfg):
    from .ppo import validate_action_pair_config
    validate_action_pair_config(cfg)
    if cfg.get('goal_curriculum') is not None:
        from .goal_curriculum import GoalCurriculum
        GoalCurriculum(cfg['goal_curriculum'])
        has_direction_training = (cfg.get('direction_objective') == 'route_set'
                                  or cfg.get('direction_learning_rate'))
        if not has_direction_training or not all(cfg.get(key) for key in (
                'record_diagnostics', 'direction_probe_enabled', 'action_pair_count_per_round')):
            raise ValueError('Goal curriculum requires navigation diagnostics, turn probes and direction updates')
    for key in ('lanes', 'rollout_steps', 'ppo_epochs', 'minibatch_size', 'microbatch_size',
                'vision_batch_size', 'feature_cache_size', 'checkpoint_interval_rounds'):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['history_frames'] != 4 or cfg['scene'] != 'FloorPlan1':
        raise ValueError('Expected four frames and FloorPlan1')
    if 'sf_target_tau' in cfg:
        tau = cfg['sf_target_tau']
        if type(tau) not in (float, int) or not 0 < tau <= 1:
            raise ValueError('sf_target_tau must be in (0, 1]')
    for key in ('pause_on_action_collapse', 'compare_update_policy', 'direction_probe_enabled',
                'sf_detach_encoder'):
        if key in cfg and type(cfg[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    if cfg.get('policy_output_activation', 'relu') not in ('relu', 'linear'):
        raise ValueError('Unsupported policy_output_activation')
    epsilon = cfg.get('turn_exploration_epsilon', 0.)
    if type(epsilon) not in (int, float) or not 0 <= epsilon <= 1:
        raise ValueError('turn_exploration_epsilon must be in [0, 1]')
    move_epsilon = cfg.get('non_stop_exploration_epsilon', 0.)
    if type(move_epsilon) not in (int, float) or not 0 <= move_epsilon <= 1 or move_epsilon and epsilon:
        raise ValueError('Invalid or conflicting non_stop_exploration_epsilon')
    if cfg['checkpoint_interval_rounds'] != 1:
        raise ValueError('Every complete round must have a recoverable checkpoint')
    if type(cfg.get('policy_forward_batch_size')) is not int or cfg['policy_forward_batch_size'] < 1:
        raise ValueError('policy_forward_batch_size must be a positive integer')
    if type(cfg['gamma']) not in (int, float) or not 0 < cfg['gamma'] <= 1 or not 0 < cfg['clip_epsilon'] < 1:
        raise ValueError('Invalid discount or PPO clipping range')
    for key in ('learning_rate', 'dual_learning_rate', 'max_grad_norm'):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    for key, expected in dict(learning_rate_schedule='linear_environment_steps',
            loss_reduction='sample_mean_feature_sum', kl_scope='goal',
            kl_reduction='latent_sum_batch_mean', dual_update='per_optimizer_step').items():
        if cfg[key] != expected:
            raise ValueError(f'Unsupported {key}: {cfg[key]}')


def cpu_copy(value):
    """Snapshot diagnostics without holding live GPU storage references."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(v) for v in value)
    return value


def process_alive(pid):
    """Never use os.kill(pid, 0) on Windows: non-console signals terminate there."""
    if type(pid) is not int or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied may mean a live process we must not compete with.
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def rewind_logs(output, offsets):
    """Drop only uncommitted tail records when explicitly resuming a checkpoint."""
    from .replay_archive import DIAGNOSTIC_LOGS
    names = ('metrics.jsonl', 'episodes.jsonl') + tuple(
        name for name in DIAGNOSTIC_LOGS if (output/name).exists())
    for name in names:
        if name not in offsets and name in DIAGNOSTIC_LOGS:
            offsets = {**offsets, name: 0}
        offset = offsets.get(name)
        path = output / name
        if type(offset) is not int or offset < 0 or not path.is_file() or path.stat().st_size < offset:
            raise ValueError(f'Invalid checkpoint log boundary: {name}={offset}')
        if offset:
            with path.open('rb') as handle:
                handle.seek(offset - 1)
                if handle.read(1) != b'\n':
                    raise ValueError(f'Checkpoint log boundary splits a record: {name}={offset}')
    for name in names:
        with (output / name).open('r+b') as handle:
            handle.truncate(offsets[name])
            handle.flush()
            os.fsync(handle.fileno())


def run(args):
    from .environment import make_room
    from .model import VUSFAModel
    from .vision import FrozenResNet50
    from .rollout import Collector
    from .sf_teacher import SFTargetTeacher
    from .behavior_stop import committed_behavior_window, behavior_pause_reason, behavior_stop_streak
    from .ppo import PPO
    from .checkpoint import build_checkpoint, atomic_save, restore_checkpoint
    from .replay_archive import ReplayArchive, log_boundaries

    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    validate_config(cfg)
    if args.rounds < 1:
        raise ValueError('--rounds must be positive')
    torch.set_num_threads(cfg['torch_cpu_threads'])
    torch.set_num_interop_threads(1)
    random.seed(cfg['seed'])
    np.random.seed(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for GPU training')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = cfg['tensor_float32']
    total_steps = args.rounds * cfg['lanes'] * cfg['rollout_steps']
    resume_path = getattr(args, 'resume', None)
    payload = None
    if resume_path is not None:
        resume_path = Path(resume_path).resolve()
        output = resume_path.parent
        if resume_path.name not in ('latest.pt', 'previous.pt') or output.parent != (ROOT / 'runs').resolve():
            raise ValueError('Resume a latest.pt or previous.pt in this project runs directory')
        if args.run_name is not None:
            raise ValueError('--run-name cannot be combined with --resume')
        payload = torch.load(resume_path, map_location='cpu', weights_only=True)
        if payload.get('config') != cfg:
            raise ValueError('Resume configuration differs from the saved run')
        if payload['learner']['total_environment_steps'] != total_steps:
            raise ValueError('Resume must retain the original --rounds training budget')
        if payload['round'] >= args.rounds:
            raise ValueError('Checkpoint already completed the requested training budget')
        old_status = json.loads((output / 'status.json').read_text(encoding='utf-8'))
        if old_status.get('status') in ('initializing', 'running') and process_alive(old_status.get('pid')):
            raise RuntimeError('Run still has a live process; refusing a concurrent resume')
        status = {k: v for k, v in old_status.items()
                  if k not in ('error', 'ended_at', 'elapsed_seconds', 'cleanup_error', 'pause_reason')}
        status.update(status='initializing', pid=os.getpid(), resumed_from=str(resume_path),
                      resumed_at=datetime.now().isoformat(timespec='seconds'))
    else:
        run_name = args.run_name or ('VUSFA_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
        if Path(run_name).name != run_name:
            raise ValueError('--run-name must be a directory name')
        output = ROOT / 'runs' / run_name
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / 'config.json', cfg)
        status = dict(status='initializing', pid=os.getpid(), run_dir=str(output),
                      requested_rounds=args.rounds, completed_rounds=0, environment_steps=0,
                      started_at=datetime.now().isoformat(timespec='seconds'))
    write_json(output / 'status.json', status)
    write_json(ROOT / 'runs' / 'latest.json', {'run_dir': str(output)})
    started = time.monotonic()
    room = vision = model = learner = collector = rollout = None
    phase, attempted_round = 'initialization', 0
    try:
        print(f'Initializing VUSFA-PPO: {cfg["scene"]}, {cfg["lanes"]} lanes x '
              f'{cfg["rollout_steps"]} steps, {cfg["ppo_epochs"]} PPO passes; output={output}', flush=True)
        vision = FrozenResNet50(ROOT / cfg['vision_weights']).to(device)
        vision.eval()
        frozen_before = tensor_digest(vision) if args.verify else None
        model = VUSFAModel(cfg).to(device)
        learner = PPO(model, cfg, total_environment_steps=total_steps)
        room = make_room(cfg, device)
        pair_sampler = None
        if cfg.get('action_pair_count_per_round', 0):
            from .action_pairs import ActionPairSampler
            phase = 'action_pair_catalog'
            pair_sampler = ActionPairSampler(room, vision, cfg)
            catalog_path = output / 'action_pair_catalog.json'
            if payload is None:
                write_json(catalog_path, pair_sampler.catalog_info)
            elif json.loads(catalog_path.read_bytes()) != pair_sampler.catalog_info:
                raise ValueError('Cannot resume with a different action pair catalog')
        teacher = SFTargetTeacher(model, tau=cfg['sf_target_tau']) if 'sf_target_tau' in cfg else None
        collector = (Collector(room, model, vision, cfg, sf_teacher=teacher)
                     if teacher is not None else Collector(room, model, vision, cfg))
        curriculum = collector.goal_curriculum if cfg.get('goal_curriculum') is not None else None
        fixed_goal = curriculum is not None and curriculum.mode == 'fixed'
        first_round = 1
        if payload is not None:
            phase = 'restore'
            if cfg.get('dynamic_route_enabled'):
                if 'route_geometry' not in payload:
                    raise ValueError('Dynamic route checkpoint has no saved geometry')
                pair_sampler.load_geometry_state_dict(payload['route_geometry'])
            restored = restore_checkpoint(payload, model, learner, collector, expected_config=cfg)
            rewind_logs(output, restored['log_offsets'])
            first_round = restored['round'] + 1
            status.update(completed_rounds=restored['round'], environment_steps=restored['environment_steps'])
            # When rolling back to previous.pt, immediately recommit that complete snapshot.
            # Do not rotate an uncommitted/newer latest.pt over the selected fallback.
            atomic_save(output / 'latest.pt', payload, retain_previous=False)
            del payload
        initial_model_digest = tensor_digest(model)
        monitor = None
        swap_monitor = None
        previous_metrics = None
        if cfg.get('direction_probe_enabled', False) and cfg.get('record_diagnostics', False):
            from .direction_monitor import TurnDirectionMonitor
            fixed_views = {'active_goal_indices': curriculum.active_goal_indices} if fixed_goal else {}
            if cfg.get('direction_objective') in ('turn_stop_far_anchor', 'route_set'):
                fixed_views['include_aligned'] = True
            monitor = TurnDirectionMonitor(room, vision, **fixed_views)
        if curriculum is not None and not fixed_goal:
            from .goal_swap_monitor import GoalSwapMonitor
            swap_monitor = GoalSwapMonitor(room, vision, cfg)
        history = (committed_behavior_window(output/'metrics.jsonl', first_round-1)
                   if monitor is not None or cfg.get('pause_on_action_collapse', False) else None)
        if history:
            previous_metrics = history[-1]
        behavior_window = history if cfg.get('pause_on_action_collapse', False) else None
        archive = None
        if cfg.get('record_diagnostics', False):
            from .update_diagnostics import UpdateDiagnostics
            learner.diagnostics = UpdateDiagnostics(output, sample_limit=128)
            learner.diagnostics.round_number = first_round-1
            archive = ReplayArchive(output, cfg)
        status.update(device=str(device), total_environment_steps=total_steps,
                      trainable_parameters=sum(p.numel() for p in model.parameters()))
        with (output/'metrics.jsonl').open('a', encoding='utf-8', buffering=1) as metrics_file, \
             (output/'episodes.jsonl').open('a', encoding='utf-8', buffering=1) as episode_file:
            if first_round == 1:
                phase = 'initial_checkpoint'
                initial = build_checkpoint(model, learner, cfg, collector, 0, 0,
                    log_offsets=log_boundaries(output, metrics_file, episode_file))
                if cfg.get('dynamic_route_enabled'):
                    initial['route_geometry'] = pair_sampler.geometry_state_dict()
                atomic_save(output/'latest.pt', initial, retain_previous=False)
                del initial
            status.update(status='running', checkpoint=str(output/'latest.pt'),
                          checkpoint_round=first_round-1)
            if curriculum is not None:
                status.update(goal_mode=curriculum.mode,
                              active_goal_indices=list(curriculum.active_goal_indices))
                if not fixed_goal:
                    status['curriculum_stage'] = curriculum.stage + 1
            write_json(output/'status.json', status)
            for round_number in range(first_round, args.rounds + 1):
                attempted_round = round_number
                rollout = None
                before = time.monotonic()
                phase = 'collection'
                rollout = collector.collect()
                sampled_at = time.monotonic()
                update_options = {}
                active_goals = curriculum.active_goal_indices if curriculum is not None else None
                if curriculum is not None:
                    rollout.metrics['active_goal_indices'] = list(active_goals)
                    if fixed_goal and rollout.metrics['goal_transition_counts'][active_goals[0]] != rollout.metrics['samples']:
                        raise RuntimeError('Fixed-goal rollout contains an inactive target')
                if pair_sampler is not None:
                    phase = 'action_pair_sampling'
                    pair_options = {'active_goal_ids': active_goals} if curriculum is not None else {}
                    if cfg.get('direction_objective') == 'route_set':
                        pair_options['rollout'] = rollout.tensors
                    pairs = pair_sampler.round_pairs(round_number, cfg['action_pair_count_per_round'],
                                                     **pair_options)
                    update_options['action_pairs'] = pairs
                    # This record goes into metrics and the archived rollout. It
                    # regenerates the independent pair stream without PPO relabelling.
                    rollout.metrics['action_pair_provenance'] = pairs.provenance
                archive_seconds = 0.0
                if archive is not None:
                    phase = 'diagnostic_archive_before_update'
                    archive_options = {'sf_teacher': teacher}
                    if cfg.get('dynamic_route_enabled'):
                        archive_options['route_examples'] = pairs
                    archive_seconds += archive.prepare(round_number, model, learner, rollout, **archive_options)
                phase = 'policy_update'
                update_started = time.monotonic()
                update_metrics = learner.update(rollout.tensors,
                    expected_fingerprint=rollout.policy_fingerprint, **update_options)
                if cfg.get('sf_scale_mode') == 'bounded_v1':
                    update_metrics['bounded_sf_metrics'] = bounded_sf_metrics(
                        rollout.tensors, update_metrics['successor_loss'])
                if teacher is not None:
                    phase = 'sf_target_update'
                    teacher.update(model)
                    update_metrics.update(sf_target_tau=cfg['sf_target_tau'],
                                          sf_target_updates=int(teacher.updates.item()))
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                updated_at = time.monotonic()
                if archive is not None:
                    phase = 'diagnostic_archive_after_update'
                    archive_seconds += archive.complete(round_number, model, learner,
                        learner.diagnostics.update_order, sf_teacher=teacher)
                completed_steps = status['environment_steps'] + rollout.metrics['samples']
                row = dict(timestamp=datetime.now().isoformat(timespec='seconds'),
                    round=round_number, requested_rounds=args.rounds,
                    total_steps=completed_steps, **rollout.metrics, **update_metrics,
                    sampling_seconds=sampled_at-before, updating_seconds=updated_at-update_started,
                    diagnostic_archive_seconds=archive_seconds,
                    diagnostic_archive_enabled=archive.enabled if archive is not None else False,
                    diagnostic_archive_warning=archive.warning if archive is not None else None,
                    steps_per_second=rollout.metrics['samples']/(time.monotonic()-before),
                    gpu_peak_allocated_mb=(torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else 0),
                    gpu_peak_reserved_mb=(torch.cuda.max_memory_reserved()/2**20 if device.type=='cuda' else 0))
                if monitor is not None:
                    phase = 'direction_probe'
                    probe_options = {'active_goals': active_goals} if curriculum is not None else {}
                    row.update(monitor.measure(model, previous_metrics, **probe_options))
                    if fixed_goal and cfg.get('sf_detach_encoder', False):
                        from .update_diagnostics import fixed_value_probe
                        row['fixed_value_probe'] = fixed_value_probe(model, monitor.state, monitor.goal)
                if swap_monitor is not None:
                    phase = 'goal_swap_probe'
                    row.update(swap_monitor.measure(model, active_goals))
                if cfg.get('direction_objective') == 'route_set':
                    phase = 'route_probe'
                    row['route_holdout'] = pair_sampler.measure_holdout(model)
                if curriculum is not None:
                    phase = 'fixed_goal_metrics' if fixed_goal else 'curriculum_evaluation'
                    row.update(curriculum.observe(row, rollout.episodes))
                    if active_goals != curriculum.active_goal_indices:
                        # New goals become eligible for future resets. Active episodes run to completion.
                        room.set_active_goals(curriculum.active_goal_indices)
                phase = 'log_commit'
                pause_reason = None
                if behavior_window is not None:
                    behavior_window.append(row)
                    row['behavior_stop_streak'] = behavior_stop_streak(behavior_window)
                    pause_reason = behavior_pause_reason(behavior_window)
                    if pause_reason:
                        row['pause_reason'] = pause_reason
                metrics_file.write(json.dumps(row, ensure_ascii=False) + '\n')
                for episode in rollout.episodes:
                    episode_file.write(json.dumps(episode, ensure_ascii=False) + '\n')
                for handle in (metrics_file, episode_file):
                    handle.flush()
                    os.fsync(handle.fileno())
                phase = 'checkpoint_commit'
                checkpoint_started = time.monotonic()
                checkpoint = build_checkpoint(model, learner, cfg, collector, round_number, completed_steps,
                    log_offsets=log_boundaries(output, metrics_file, episode_file))
                if cfg.get('dynamic_route_enabled'):
                    checkpoint['route_geometry'] = pair_sampler.geometry_state_dict()
                atomic_save(output/'latest.pt', checkpoint, retain_previous=True)
                del checkpoint
                checkpoint_seconds = time.monotonic() - checkpoint_started
                # Status counts only committed, recoverable rounds.
                status.update(completed_rounds=round_number, environment_steps=completed_steps,
                              checkpoint_round=round_number, checkpoint_seconds=checkpoint_seconds,
                              last_round_wall_seconds=time.monotonic()-before)
                if curriculum is not None and not fixed_goal:
                    status.update(curriculum_stage=curriculum.stage + 1,
                                  active_goal_indices=list(curriculum.active_goal_indices))
                if pause_reason:
                    status.update(status='paused', pause_reason=pause_reason)
                write_json(output/'status.json', status)
                previous_metrics = row
                action_text='/'.join(f'{c/row["samples"]:.1%}' for c in row['action_counts'])
                print(f'{row["timestamp"]} VUSFA PPO 轮={round_number}/{args.rounds} '
                      f'步={row["total_steps"]:,} 奖励/步={row["mean_reward"]:+.4f} '
                      f'成功/结束={row["successes"]}/{row["completed_episodes"]} '
                      f'前/后/左/右/停={action_text} 熵={row["entropy"]:.3f} '
                      f'价值损失={row["value_loss"]:.4g} SF损失={row["successor_loss"]:.4g} '
                      f'n步估值MAE={row["value_target_mae"]:.4g} KL={row["approximate_kl"]:.4g} '
                      f'梯度裁剪={row["gradient_clips"]}/{row["optimizer_steps"]} '
                      f'目标KL={row["kl_loss"]:.4g} β={row["beta"]:.3g} LR={row["learning_rate"]:.3g} '
                      f'数据复用={row["sample_reuse_min"]}遍 速度={row["steps_per_second"]:.1f}步/s', flush=True)
                rollout = None
                if pause_reason:
                    print(f'训练已暂停：{pause_reason["message"]}', flush=True)
                    break
        phase = 'final_validation'
        validation = dict(weights_changed=tensor_digest(model) != initial_model_digest,
                          final_checkpoint=str(output/'latest.pt'))
        if args.verify:
            validation['frozen_resnet_unchanged'] = tensor_digest(vision) == frozen_before
            saved = torch.load(output/'latest.pt', map_location='cpu', weights_only=True)
            restored_model = VUSFAModel(cfg).to(device)
            restored_model.load_state_dict(saved['model'], strict=True)
            validation['checkpoint_roundtrip_exact'] = tensor_digest(restored_model) == tensor_digest(model)
            restored_learner = PPO(restored_model, cfg, total_environment_steps=total_steps)
            restored_learner.load_state_dict(saved['learner'])
            validation['learner_clock_roundtrip_exact'] = all(
                getattr(restored_learner, key) == getattr(learner, key)
                for key in ('beta', 'completed_environment_steps', 'total_environment_steps',
                            'optimizer_steps', 'dual_updates'))
            if learner.direction is not None:
                validation['learner_clock_roundtrip_exact'] &= (
                    restored_learner.direction.steps == learner.direction.steps)
            if not all(validation[key] for key in ('weights_changed','frozen_resnet_unchanged',
                                                   'checkpoint_roundtrip_exact','learner_clock_roundtrip_exact')):
                raise AssertionError(validation)
        write_json(output/'validation.json', validation)
        if status['status'] != 'paused':
            status['status'] = 'completed'
    except BaseException as exc:
        status.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                      error=repr(exc), failure_phase=phase, attempted_round=attempted_round)
        # The last committed latest/previous checkpoint is never overwritten by partial updates.
        diagnostic = dict(error=repr(exc), traceback=traceback.format_exc(), phase=phase,
                          attempted_round=attempted_round, committed_round=status['completed_rounds'],
                          resumable_checkpoint=str(output/'latest.pt'))
        if hasattr(exc, 'distance_context'):
            diagnostic['distance_context'] = exc.distance_context
        try:
            write_json(output/'failure.json', diagnostic)
            if rollout is not None and model is not None and learner is not None:
                atomic_save(output/'failure_debug.pt', dict(resumable=False, diagnostic=diagnostic,
                    config=cfg, model=cpu_copy(model.state_dict()), learner=cpu_copy(learner.state_dict()),
                    batch=cpu_copy(rollout.tensors), policy_fingerprint=rollout.policy_fingerprint),
                    retain_previous=False)
        except Exception as diagnostic_error:
            status['diagnostic_save_error'] = repr(diagnostic_error)
        raise
    finally:
        try:
            if room is not None:
                room.close()
        except Exception as cleanup_error:
            status['cleanup_error'] = repr(cleanup_error)
            if status['status'] == 'completed':
                status['status'] = 'failed'
                raise
        finally:
            status.update(ended_at=datetime.now().isoformat(timespec='seconds'),
                          elapsed_seconds=time.monotonic()-started)
            try:
                write_json(output/'status.json', status)
            except Exception as status_error:
                print(f'Unable to write final status: {status_error!r}', file=sys.stderr, flush=True)
                if status['status'] == 'completed':
                    raise
            print(f'Run stopped: {status["status"]}; {status["completed_rounds"]} committed rounds; {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs'/'single_room.json')
    parser.add_argument('--rounds', type=int, required=True, help='Explicit number of collection/update rounds')
    parser.add_argument('--run-name')
    parser.add_argument('--resume', type=Path, help='Resume a complete latest.pt or previous.pt; keep --rounds unchanged')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--verify', action='store_true', help='Check frozen backbone and checkpoint round-trip')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
