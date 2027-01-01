from vusfa.checkpoint import build_checkpoint, restore_checkpoint, _collector_snapshot


def build(model, learner, config, collector, round_number, steps, *, log_offsets):
    parts = collector.parts
    payload = build_checkpoint(model, learner, config, parts[0], round_number, steps,
                               log_offsets=log_offsets)
    first = payload.pop('collector')
    payload['room_collectors'] = {parts[0].room.scene: first}
    for part in parts[1:]:
        if part.round_number != round_number:
            raise ValueError('Cannot checkpoint incomplete room collection')
        payload['room_collectors'][part.room.scene] = _collector_snapshot(part)
    payload['four_room_version'] = 1
    payload['global_goal_curriculum'] = collector.goal_curriculum.state_dict()
    return payload


def restore(payload, model, learner, collector, *, expected_config):
    scenes = list(collector.room.rooms)
    if payload.get('four_room_version') != 1 or list(payload['room_collectors']) != scenes:
        raise ValueError('Checkpoint belongs to another task or room order')
    for part in collector.parts:
        state = payload['room_collectors'][part.room.scene]
        if state['distance_field_sha256'] != part.room.distance_field_sha256:
            raise ValueError('Room distance table changed since checkpoint')
        restored = restore_checkpoint(dict(payload, collector=state), model, learner, part,
                                      expected_config=expected_config)
    collector.goal_curriculum.load_state_dict(payload['global_goal_curriculum'])
    collector.round_number = restored['round']
    if collector.goal_curriculum.completed_rounds != collector.round_number:
        raise ValueError('Goal allocation and training clocks disagree')
    return restored
