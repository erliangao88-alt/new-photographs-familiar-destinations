"""Locally qualified iTHOR goal pools and reproducible held-out episodes."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from .nativebridge.wire import check_locobot_geometry


from .paths import ASSET_ROOT

DEFAULT_PROTOCOL = ASSET_ROOT / 'protocol'
DEFAULT_CATALOG = ASSET_ROOT / 'targets.json'
AGENT_PROFILE = 'locobot'
BASES = (1, 201, 301, 401)
PAPER_ROOMS = tuple(f'FloorPlan{base}' for base in BASES)
SPLITS = ('paper_train', 'train', 'validation', 'test')
RGB_LIMITS = {'mean_abs_255': 0.5, 'channel_delta': 8, 'fraction_over': 0.005}


def scene_pools():
    pools = {name: [] for name in ('train', 'validation', 'test')}
    for base in BASES:
        for offset in range(30):
            name = 'train' if offset < 20 else 'validation' if offset < 25 else 'test'
            pools[name].append(f'FloorPlan{base + offset}')
    return pools


def legacy_goals(folder):
    data = json.loads((Path(folder)/'protocol.json').read_text('utf-8'))
    if data.get('schema') != 1: raise ValueError('Expected the original disk navigation manifest.')
    return data['rooms']


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def player_files(executable):
    player = Path(executable).resolve()
    data = player.parent / (player.stem + '_Data')
    managed = ('AI2-THOR-Base.dll', 'Assembly-CSharp.dll', 'Assembly-CSharp-firstpass.dll')
    return {path.name: path for path in (
        player, player.parent / 'UnityPlayer.dll', data / 'data.unity3d',
        *(data / 'Managed' / name for name in managed))}


@lru_cache(maxsize=96)
def _cached_digest(path, fingerprint):
    return sha256(path)


def verify_file(path, expected):
    stat = path.stat()
    fingerprint = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if _cached_digest(path, fingerprint) != expected:
        raise ValueError(f'File differs from the qualified protocol: {path}')


class NavigationProtocol:
    def __init__(self, folder=DEFAULT_PROTOCOL):
        self.folder = Path(folder).resolve()
        self.data = json.loads((self.folder / 'protocol.json').read_text('utf-8'))
        if (self.data.get('schema') != 2 or self.data.get('agent_profile') != AGENT_PROFILE
                or self.data.get('rgb_limits') != RGB_LIMITS):
            raise ValueError('This navigation protocol must be qualified for the native LoCoBot.')
        self.rooms = self.data['rooms']
        pools = scene_pools()
        for name, expected in pools.items():
            if self.data['splits'][name] != [s for s in expected if s in self.rooms]:
                raise ValueError(f'Invalid or overlapping scene split: {name}')
        if (self.data['splits']['paper_train'] != list(PAPER_ROOMS)
                or any(name not in self.rooms for name in PAPER_ROOMS)
                or set(self.rooms) != set().union(*(set(self.data['splits'][s]) for s in pools))):
            raise ValueError('Qualified room membership does not match the published splits.')

    def verify_player(self, executable):
        files = player_files(executable)
        expected = self.data['player_sha256']
        if set(expected) != set(files):
            raise ValueError('Player artifact list does not match the accepted executable.')
        for name, path in files.items():
            verify_file(path, expected[name])

    def scenes(self, split):
        if split not in SPLITS: raise ValueError(f'Unknown split {split!r}. Choose one of {SPLITS}.')
        return tuple(self.data['splits'][split])

    def room(self, scene, split):
        if scene not in self.scenes(split):
            raise ValueError(f'{scene!r} is outside the qualified {split!r} split.')
        return self.rooms[scene]

    def check_layout(self, scene, info):
        layout = info.get('layout') or {}
        if (layout.get('sceneSignature') != self.rooms[scene]['scene_signature']
                or not layout.get('fixedLayout') or layout.get('automaticPhysics') is not False):
            raise RuntimeError(f'{scene} layout differs from its qualified scene signature.')

    def check_goal(self, scene, entry, frame, info):
        self.check_layout(scene, info)
        if info.get('profile') != AGENT_PROFILE:
            raise RuntimeError('The worker did not return a native LoCoBot image pair.')
        check_locobot_geometry(info.get('geometry') or {})
        actual = info['goal_position']
        if (max(abs(entry['position'][k] - actual[k]) for k in 'xyz') > .001
                or abs((info['goal_heading_deg'] - entry['yaw'] + 180) % 360 - 180) > .01):
            raise RuntimeError(f'{scene} goal pose differs from the qualified goal.')
        room = self.rooms[scene]
        path = self.folder / 'goals' / (scene + '.npz')
        verify_file(path, room['archive_sha256'])
        with np.load(path, allow_pickle=False) as archive:
            reference = archive['images'][entry['image_index']]
        if frame.shape != (224,224,3) or frame.dtype != np.uint8 or frame.shape != reference.shape:
            raise RuntimeError('Goal must be a 224×224 RGB8 observation.')
        diff = np.abs(frame.astype(np.int16) - reference)
        mae = float(diff.mean())
        fraction = float(np.mean(diff.max(axis=-1) > RGB_LIMITS['channel_delta']))
        if mae > RGB_LIMITS['mean_abs_255'] or fraction > RGB_LIMITS['fraction_over']:
            raise RuntimeError(f'{scene} goal RGB differs from qualifying frame: MAE={mae}, fraction={fraction}')
        return {'mean_abs_255': mae, 'fraction_over': fraction}
