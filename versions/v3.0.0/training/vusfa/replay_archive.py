"""Lossless offline audit records. Never used as training replay or extra data."""
import json
import os
from pathlib import Path
import shutil
import time

import torch

from .checkpoint import atomic_save, cpu_snapshot, _rng_snapshot


class ReplayArchive:
    def __init__(self, output, config):
        self.output = Path(output)
        self.directory = self.output / 'replay'
        self.directory.mkdir(exist_ok=True)
        self.config = dict(config)
        self.index = self.output / 'replay_index.jsonl'
        self.index.touch(exist_ok=True)
        self.enabled = True
        self.warning = None
        self.max_bytes = int(config.get('diagnostic_archive_max_gib', 240) * 2**30)
        self.used_bytes = sum(p.stat().st_size for p in self.directory.glob('*.pt'))

    def _record(self, entry):
        with self.index.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())

    def _save(self, path, payload):
        old_size = path.stat().st_size if path.exists() else 0
        atomic_save(path, payload, retain_previous=False)
        self.used_bytes += path.stat().st_size - old_size

    def prepare(self, round_number, model, learner, rollout, *, sf_teacher=None, route_examples=None):
        start = time.monotonic()
        if not self.enabled:
            return 0.0
        if self.used_bytes >= self.max_bytes or shutil.disk_usage(self.output).free < 30*2**30:
            self.enabled = False
            self.warning = 'Replay archive budget reached; metrics and recoverable latest/previous checkpoints remain enabled.'
            self._record(dict(round=round_number, phase='archive_budget_reached', warning=self.warning))
            return time.monotonic()-start
        from .rollout_diagnostics import pack_rollout_cpu
        prefix = self.directory / f'round_{round_number:05d}'
        # Capture the exact RNG state before PPO creates the first permutation.
        before = dict(schema_version=1, role='offline_diagnostic_not_training_replay',
            round=round_number, model=cpu_snapshot(model.state_dict()),
            learner=cpu_snapshot(learner.state_dict()), rng=_rng_snapshot(), config=self.config,
            policy_fingerprint=rollout.policy_fingerprint)
        if sf_teacher is not None:
            before['sf_teacher'] = cpu_snapshot(sf_teacher.state_dict())
        self._save(prefix.with_suffix('.before.pt'), before)
        del before
        packed = pack_rollout_cpu(rollout)
        if route_examples is not None:
            # The dynamic teacher uses geometry seen in earlier rounds. Store the
            # exact supervised batch so replay does not depend on a live simulator.
            packed['route_supervision'] = {
                k: cpu_snapshot(getattr(route_examples, k))
                for k in ('state', 'allowed', 'optimal', 'comparison', 'group',
                          'goal_index', 'pair_id')
            }
            # Every row for one goal uses one repeated frozen target image.
            ids = route_examples.goal_index
            packed['route_supervision']['goal_features'] = {
                int(g): cpu_snapshot(route_examples.goal[(ids == g).nonzero()[0, 0], 0])
                for g in ids.unique().tolist()
            }
        self._save(prefix.with_suffix('.rollout.pt'), packed)
        self._record(dict(round=round_number, phase='prepared',
            before=str(prefix.with_suffix('.before.pt').name),
            rollout=str(prefix.with_suffix('.rollout.pt').name),
            samples=len(rollout.tensors['actions']), archive_bytes=self.used_bytes))
        return time.monotonic()-start

    def complete(self, round_number, model, learner, order, *, sf_teacher=None):
        start = time.monotonic()
        if not self.enabled:
            return 0.0
        prefix = self.directory / f'round_{round_number:05d}'
        after = dict(schema_version=1, round=round_number,
            model=cpu_snapshot(model.state_dict()), beta=learner.beta,
            optimizer_steps=learner.optimizer_steps, rng=_rng_snapshot(),
            update_order=cpu_snapshot(order))
        if sf_teacher is not None:
            after['sf_teacher'] = cpu_snapshot(sf_teacher.state_dict())
        self._save(prefix.with_suffix('.after.pt'), after)
        self._record(dict(round=round_number, phase='completed',
                         after=str(prefix.with_suffix('.after.pt').name),archive_bytes=self.used_bytes))
        return time.monotonic()-start


DIAGNOSTIC_LOGS = ('update_diagnostics.jsonl', 'detailed_loss.jsonl', 'replay_index.jsonl')


def log_boundaries(output, metrics_file, episode_file):
    result = {'metrics.jsonl': metrics_file.tell(), 'episodes.jsonl': episode_file.tell()}
    for name in DIAGNOSTIC_LOGS:
        path = Path(output) / name
        if path.exists():
            result[name] = path.stat().st_size
    return result
