"""Public environment factory for the fixed five-goal FloorPlan1 task."""
import json

from .env.fine_env import FineRoom, POTENTIAL_DISCOUNT, POTENTIAL_REWARD_VERSION
from .env.paths import ASSET_ROOT, PROJECT_ROOT
from .env.protocol import verify_file

ACTION_NAMES = ('forward', 'backward', 'left', 'right', 'STOP')
GOAL_POSE_INDICES = (1740, 144, 1122, 3324, 2610)
WINDOW_CATALOG = 'kitchen_window1218_v1'
WINDOW_GOAL_POSE_INDICES = (1740, 1218, 1122, 3324, 2610)
WINDOW_ASSETS = PROJECT_ROOT / 'experiments' / 'kitchen_multigoal' / 'window1218_assets'


def verify_assets(catalog=None):
    """Check the frozen native camera, transition and walking-distance receipts."""
    from .env.fine_distance_field import verify_distance_fields

    if catalog not in (None, WINDOW_CATALOG):
        raise ValueError(f'Unknown kitchen goal catalog: {catalog!r}')
    asset_root = WINDOW_ASSETS if catalog == WINDOW_CATALOG else ASSET_ROOT
    anchors = asset_root / 'anchors'
    expected = WINDOW_GOAL_POSE_INDICES if catalog == WINDOW_CATALOG else GOAL_POSE_INDICES
    meta = json.loads((anchors / 'FloorPlan1.json').read_bytes())
    if tuple(meta['goal_pose_indices']) != expected:
        raise ValueError('The fixed five-goal catalog changed')
    for path, digest in (
        (anchors / 'FloorPlan1.poses.npy', meta['pose_sha256']),
        (anchors / 'FloorPlan1.rgb.npy', meta['rgb_sha256']),
        (asset_root / 'cardinal' / 'FloorPlan1.npz', meta['legacy_sha256']),
    ):
        verify_file(path, digest)
    verify_distance_fields(['FloorPlan1'], folder=anchors)
    return meta


def make_room(config: dict, device) -> FineRoom:
    """Construct 32 independent lanes by default; native rendering starts lazily.

    Keys: scene, lanes, seed, max_episode_steps, history_frames, mask_enabled.
    The same keys may be nested in ``environment`` or ``env``. Rewards, uniform
    starts, actions and the five native goals are part of the fixed task.
    """
    values = dict(config)
    values.update(config.get('env', {}))
    values.update(config.get('environment', {}))
    if values.get('scene', 'FloorPlan1') != 'FloorPlan1':
        raise ValueError('This experiment uses only the qualified FloorPlan1 scene')
    max_steps = values.get('max_episode_steps', 512)
    if type(max_steps) is not int or not 1 <= max_steps <= 512:
        raise ValueError('max_episode_steps must be an integer in [1,512]')
    mask_enabled = values.get('mask_enabled', True)
    if type(mask_enabled) is not bool:
        raise ValueError('mask_enabled must be boolean')
    reward_version = values.get('reward_version')
    if reward_version not in (None, POTENTIAL_REWARD_VERSION):
        raise ValueError(f'Unknown reward_version: {reward_version}')
    gamma = values.get('gamma', POTENTIAL_DISCOUNT)
    if reward_version and gamma != config.get('gamma', gamma):
        raise ValueError('Environment reward discount must equal the training discount')
    catalog = values.get('goal_catalog')
    verify_assets(catalog)
    asset_root = WINDOW_ASSETS if catalog == WINDOW_CATALOG else ASSET_ROOT
    return FineRoom(
        asset_root / 'cardinal' / 'FloorPlan1.npz', device=device,
        lanes=values.get('lanes', 32), seed=values.get('seed', 351),
        max_steps=max_steps, history_frames=values.get('history_frames', 4),
        mask_enabled=mask_enabled, anchor_dir=asset_root / 'anchors',
        step_reward=-.01, success_reward=10., task_mode='guide_stop',
        far_start_probability=0., pixel_tolerance=0., reward_version=reward_version, gamma=gamma,
        goal_allocation=values.get('goal_allocation', 'uniform_per_episode'),
    )
