"""Train VUSFA jointly on four independently simulated AI2-THOR rooms."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import hashlib
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

from experiments.kitchen_multigoal.driver import validate as validate_single
from experiments.kitchen_multigoal.multigoal import AllKitchenGoals
from experiments.kitchen_multigoal.source6_kl import Source6Diagnostics, Source6PPO
from vusfa import action_pairs, checkpoint, direction_monitor, environment, goal_curriculum
from vusfa import goal_swap_monitor, ppo, rollout, rollout_diagnostics, train, update_diagnostics
from vusfa.env.nativebridge import thor_env
from . import checkpoints
from .collection import Rooms, pack_multiroom
from .probes import SwapProbes, TurnProbes


ROOT = Path(__file__).resolve().parent
SCENES = ['FloorPlan1', 'FloorPlan201', 'FloorPlan301', 'FloorPlan401']


class FourNativeRooms(Rooms):
    def __init__(self, cfg, device):
        # Scheduling belongs to the runtime so a committed serial rollout can
        # be resumed without changing the authenticated learning configuration.
        super().__init__(dict(cfg, native_player_slots=4), device)


def validate(cfg):
    if cfg['scenes'] != SCENES or cfg['lanes'] != 4*cfg['lanes_per_room']:
        raise ValueError('Invalid room list or total lane count')
    if cfg['feature_cache_size'] % 4 or not 0 < cfg['microbatch_size'] <= cfg['minibatch_size']:
        raise ValueError('Invalid cache or PPO batch size')
    if hashlib.sha256((ROOT/'assets/catalog.json').read_bytes()).hexdigest() != cfg['catalog_sha256']:
        raise ValueError('Target catalog changed since this run was configured')
    validate_single(dict(cfg, scene='FloorPlan1', goal_catalog='kitchen_window1218_v1'))


def run(mode, resume=None):
    from .parallel_collection import FourWayCollectors
    from .routes import MultiRoutes
    root = ROOT / 'acceptance' if mode == 'verify' else ROOT
    if resume:
        output = resume.resolve(strict=True).parent
        if output.parent != root/'runs' or resume.name not in ('latest.pt','previous.pt'):
            raise ValueError('Expected a four-room training checkpoint')
        cfg = json.loads((output/'config.json').read_bytes())
        name = None
    else:
        cfg = json.loads((ROOT/'config.json').read_bytes())
        cfg['catalog_sha256'] = hashlib.sha256((ROOT/'assets/catalog.json').read_bytes()).hexdigest()
        if mode == 'verify':
            cfg['training_rounds'] = 1
        name = datetime.now().strftime('FourRoom20_%Y%m%d_%H%M%S_%f')
        output = root/'runs'/name
    validate(cfg)
    (root/'runs').mkdir(parents=True, exist_ok=True)
    import tempfile
    start = thor_env.ThorImageGoalEnv._start
    def make_rooms(config, device):
        room_group = FourNativeRooms(config, device)
        status = json.loads((output/'status.json').read_bytes())
        record = dict(time=datetime.now().isoformat(timespec='seconds'), pid=status['pid'],
                      resume_from=resume.name if resume else None, rooms_per_wave=4,
                      resume_checkpoint_round=status.get('checkpoint_round') if resume else None,
                      native_players=4, waves=[SCENES])
        with (output/'execution.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record)+'\n')
        print('采样并行度 4：厨房、客厅、卧室、浴室同时采样，四房采齐后统一更新 PPO。', flush=True)
        return room_group
    with ExitStack() as stack:
        # The legacy runner imports the implementations at run time. Bind only this
        # training process; the original kitchen entry point remains independent.
        native_start = FunctionType(start.__code__, dict(start.__globals__, HERE=output),
                                    start.__name__, start.__defaults__, start.__closure__)
        for module, member, impl in (
            (train,'ROOT',root),(train,'validate_config',validate),
            (environment,'make_room',make_rooms),(rollout,'Collector',FourWayCollectors),
            (goal_curriculum,'GoalCurriculum',AllKitchenGoals),(ppo,'PPO',Source6PPO),
            (action_pairs,'ActionPairSampler',MultiRoutes),
            (direction_monitor,'TurnDirectionMonitor',TurnProbes),(goal_swap_monitor,'GoalSwapMonitor',SwapProbes),
            (update_diagnostics,'UpdateDiagnostics',Source6Diagnostics),
            (rollout_diagnostics,'pack_rollout_cpu',pack_multiroom),
            (checkpoint,'build_checkpoint',checkpoints.build),(checkpoint,'restore_checkpoint',checkpoints.restore),
            (thor_env.ThorImageGoalEnv,'_start',native_start)):
            stack.enter_context(patch.object(module,member,impl))
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='four_room_')))/'config.json'
        tmp.write_text(json.dumps(cfg), encoding='utf-8')
        train.run(SimpleNamespace(config=tmp, rounds=cfg['training_rounds'], device='cuda',
                                  verify=(mode=='verify'), run_name=name, resume=resume))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['verify','train'])
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    run(args.mode,args.resume)
