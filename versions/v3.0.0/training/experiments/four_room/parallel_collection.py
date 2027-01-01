"""Collect pairs or all four rooms concurrently on a single fixed PPO policy."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import nullcontext
from threading import Lock
from time import perf_counter

import numpy as np
import torch
from torch.overrides import TorchFunctionMode

from .collection import FourCollectors
from .environment import SCENES


class _RoomSamplingRNG(TorchFunctionMode):
    """Keep both sampling calls in the legacy collector on a room-local RNG.

    TorchFunctionMode is local to this thread. PPO and the other rooms retain their
    own generators. A committed round suffices to reconstruct the next RNG after
    loading a serial, pairwise or four-way checkpoint.
    """
    def __init__(self, device, base_seed, round_number, room_index):
        seed = np.random.SeedSequence([base_seed, round_number, room_index, 42611])
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(int(seed.generate_state(1, dtype=np.uint64)[0]))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if func is torch.randn or func is torch.multinomial:
            options = dict(options, generator=self.generator)
        return func(*args, **options)


class _ReadOnlyPolicy:
    """The main thread sets evaluation mode before any worker starts."""
    def __init__(self, model):
        self.model = model

    def eval(self):
        if self.model.training:
            raise RuntimeError('Policy was put in training mode during collection')
        return self

    def state_dict(self):
        return self.model.state_dict()

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class _SharedVision:
    """Serialize expensive visual forwards while native Players run concurrently."""
    def __init__(self, vision):
        self.vision = vision
        self.lock = Lock()

    def __call__(self, images):
        with self.lock:
            return self.vision(images)


def _ipc_overlap(left, right):
    """Seconds for which both slots had a native chunk in flight."""
    i = j = 0
    overlap = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        overlap += max(0., min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return overlap


def _all_ipc_overlap(intervals):
    """Length of the intersection of every room's disjoint native IPC intervals."""
    if not intervals or any(not spans for spans in intervals):
        return 0.
    events = sorted((at, change) for spans in intervals for start, end in spans
                    for at, change in ((start, 1), (end, -1)))
    active = 0
    previous = events[0][0]
    overlap = 0.
    for at, change in events:
        if active == len(intervals):
            overlap += at - previous
        active += change
        previous = at
    return overlap


class _ConcurrentCollectors(FourCollectors):
    def __init__(self, room, model, vision, config, *, sf_teacher):
        if tuple(room.rooms) != tuple(SCENES):
            raise ValueError('Concurrent scheduling requires the declared four-room order')
        self.model = model
        self.seed = config['seed']
        # One frozen backbone with the same encoder batch size; each room retains
        # its own feature IDs and cache. The learner still owns the original model.
        super().__init__(room, _ReadOnlyPolicy(model), _SharedVision(vision), config, sf_teacher=sf_teacher)
        self.pool = room.collector_cleanup.enter_context(
            ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix='four-room-collector'))

    def _one_room(self, index, round_number, stream):
        part = self.parts[index]
        if part.round_number != round_number - 1:
            raise RuntimeError('Room and shared rollout clocks disagree before collection')
        service = part.room.service
        # Use the trainer's CUDA stream in all workers. This preserves stream
        # ordering for shared inference and merged tensors without extra workspaces
        # on separate user streams. CPU rendering and IPC can still overlap.
        gpu = torch.cuda.stream(stream) if stream is not None else nullcontext()
        with gpu, service.scene_lease(), _RoomSamplingRNG(part.room.device, self.seed, round_number, index):
            service.take_request_intervals()
            begin = perf_counter()
            rollout = part.collect()
            end = perf_counter()
            intervals = service.take_request_intervals()
        return rollout, (begin, end), intervals

    def _run_wave(self, indices, round_number, stream):
        futures = [self.pool.submit(self._one_room, index, round_number, stream) for index in indices]
        # The barrier also joins peers when one worker fails. No partially sampled
        # batch reaches the learner. Always return in stable catalog order.
        wait(futures)
        return [f.result() for f in futures]

    def _shared_stream(self):
        device = torch.device(self.parts[0].room.device)
        return torch.cuda.current_stream(device) if device.type == 'cuda' else None


class PairwiseCollectors(_ConcurrentCollectors):
    worker_count = 2

    def _room_rollouts(self):
        self.model.eval()
        round_number = self.round_number + 1
        stream = self._shared_stream()
        start = perf_counter()
        self.pair_metrics = []
        for pair in ((0, 1), (2, 3)):
            outputs = self._run_wave(pair, round_number, stream)
            (a, b), (c, d) = (out[1] for out in outputs)
            spans = [out[2] for out in outputs]
            self.pair_metrics.append(dict(
                scenes=[self.parts[i].room.scene for i in pair],
                began_seconds=min(a, c) - start, ended_seconds=max(b, d) - start,
                collector_overlap_seconds=max(0., min(b, d) - max(a, c)),
                native_request_counts=[len(ss) for ss in spans],
                native_request_seconds=[sum(y-x for x, y in ss) for ss in spans],
                native_overlap_seconds=_ipc_overlap(*spans),
            ))
            for i, out in zip(pair, outputs):
                yield i, self.parts[i], out[0]

    def collect(self):
        rollout = super().collect()
        first, second = self.pair_metrics
        if first['ended_seconds'] > second['began_seconds']:
            raise RuntimeError('The two scheduled room pairs overlapped')
        rollout.metrics['collection_pairs'] = self.pair_metrics
        return rollout


class FourWayCollectors(_ConcurrentCollectors):
    worker_count = 4

    def __init__(self, room, model, vision, config, *, sf_teacher):
        super().__init__(room, model, vision, config, sf_teacher=sf_teacher)
        slots = [part.room.service.slot_index for part in self.parts]
        if len(set(slots)) != self.worker_count:
            raise ValueError(f'Four concurrent rooms need distinct native slots, got {slots}')

    def _room_rollouts(self):
        self.model.eval()
        round_number = self.round_number + 1
        stream = self._shared_stream()
        start = perf_counter()
        outputs = self._run_wave(range(self.worker_count), round_number, stream)
        end = perf_counter()
        starts = [output[1][0] for output in outputs]
        ends = [output[1][1] for output in outputs]
        spans = [output[2] for output in outputs]
        self.wave_metrics = dict(
            scenes=[part.room.scene for part in self.parts],
            worker_count=self.worker_count,
            wall_seconds=end - start,
            started_seconds=[ts - start for ts in starts],
            ended_seconds=[ts - start for ts in ends],
            collector_seconds=[b-a for a,b in zip(starts, ends)],
            collector_four_way_overlap_seconds=max(0., min(ends) - max(starts)),
            native_request_counts=[len(series) for series in spans],
            native_request_seconds=[sum(b-a for a,b in series) for series in spans],
            native_four_way_overlap_seconds=_all_ipc_overlap(spans),
        )
        for i, out in enumerate(outputs):
            yield i, self.parts[i], out[0]

    def collect(self):
        rollout = super().collect()
        rollout.metrics['collection_wave'] = self.wave_metrics
        return rollout
