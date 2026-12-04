"""Verify a completed full-size acceptance round and restore all four native episodes."""
import json
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.kitchen_multigoal.multigoal import AllKitchenGoals
from experiments.kitchen_multigoal.source6_kl import Source6PPO
from vusfa import goal_curriculum
from vusfa.model import VUSFAModel
from vusfa.sf_teacher import SFTargetTeacher
from vusfa.train import tensor_digest
from vusfa.vision import FrozenResNet50
from . import checkpoints
from .parallel_collection import FourWayCollectors
from .train import ROOT, SCENES, FourNativeRooms, validate


def verify():
    run = Path(json.loads((ROOT/'acceptance/runs/latest.json').read_bytes())['run_dir'])
    row = json.loads((run/'metrics.jsonl').read_bytes())
    status = json.loads((run/'status.json').read_bytes())
    validation = json.loads((run/'validation.json').read_bytes())
    assert status['status'] == 'completed' and row['total_steps'] == 8192
    assert row['optimizer_steps'] == 64 and row['sample_reuse_min'] == row['sample_reuse_max'] == 4
    assert all(validation[k] for k in ('frozen_resnet_unchanged','weights_changed','checkpoint_roundtrip_exact',
                                       'learner_clock_roundtrip_exact'))
    assert len(row['goal_transition_counts']) == 20 and set(row['goal_transition_counts']) == {408,412}
    assert len(row['room_metrics']) == 4 and all(m['samples']==2048 for m in row['room_metrics'].values())
    wave = row['collection_wave']
    assert wave['scenes'] == SCENES and wave['worker_count'] == 4
    assert len(wave['native_request_counts']) == 4 and min(wave['native_request_counts']) > 0
    assert wave['collector_four_way_overlap_seconds'] > 0 and wave['native_four_way_overlap_seconds'] > 0
    supervision = row['action_pair_provenance']
    assert supervision['group_counts'] == [64]*4 and supervision['samples'] == 256
    assert all(m['samples']==64 for m in supervision['by_room'].values())
    assert all(g['count']>0 for s in row['route_holdout']['by_room'].values() for g in s['by_group'].values())
    payload = torch.load(run/'latest.pt', weights_only=True, map_location='cpu')
    cfg = payload['config']
    validate(cfg)
    torch.set_num_threads(cfg['torch_cpu_threads'])
    model = VUSFAModel(cfg).cuda()
    learner = Source6PPO(model,cfg,total_environment_steps=row['total_steps'])
    vision = FrozenResNet50(cfg['vision_weights']).cuda().eval()
    teacher = SFTargetTeacher(model, tau=cfg['sf_target_tau'])
    rooms = FourNativeRooms(cfg, 'cuda')
    try:
        from .routes import MultiRoutes
        route_teacher = MultiRoutes(rooms, vision, cfg)
        route_teacher.load_geometry_state_dict(payload['route_geometry'])
        with patch.object(goal_curriculum,'GoalCurriculum',AllKitchenGoals):
            collector = FourWayCollectors(rooms,model,vision,cfg,sf_teacher=teacher)
        restored = checkpoints.restore(payload,model,learner,collector,expected_config=cfg)
        assert restored['round']==collector.round_number==1 and learner.optimizer_steps==64
        for part in collector.parts:
            state = payload['room_collectors'][part.room.scene]
            for key, value in state['lanes'].items():
                assert torch.equal(getattr(part.room,key).cpu(),value), (part.room.scene,key)
            assert torch.equal(part.episode_returns.cpu(),state['accumulators']['episode_returns'])
            assert len(part.room._pictures)==len(state['pictures'])
            assert part.goal_curriculum.completed_rounds==1
        print(json.dumps(dict(run=str(run), model_sha256=tensor_digest(model), restored_scenes=list(rooms.rooms),
                              steps=row['total_steps'], counts=row['goal_transition_counts'],
                              optimizer_steps=learner.optimizer_steps, allocated_mib=row['gpu_peak_allocated_mb'],
                              reserved_mib=row['gpu_peak_reserved_mb']), indent=2))
    finally:
        rooms.close()


if __name__ == '__main__':
    verify()
