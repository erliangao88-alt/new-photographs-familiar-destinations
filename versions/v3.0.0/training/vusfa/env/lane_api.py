"""Lane selection and RGB gathering shared by the native room API."""
import numpy as np
import torch

def _host_indices(value, name):
    """Validate integer vectors before casting, including callers passing GPU tensors."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.ndim != 1 or (array.size and array.dtype.kind not in 'iu'):
        raise ValueError(f'{name} must be a one-dimensional integer vector')
    return array.astype(np.int64, copy=False)

def _bounds(array, stop, name):
    if np.any((array < 0) | (array >= stop)):
        raise ValueError(f'{name} outside [0,{stop})')

class LaneAPI:
    def _lane_indices(self, lanes):
        if lanes is None:
            return self._all
        idx = torch.as_tensor(lanes, device=self.device)
        if idx.ndim != 1 or (idx.numel() and idx.dtype not in
                (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            raise ValueError('lanes must be an integer vector')
        idx = idx.to(torch.long)
        if bool(((idx < 0) | (idx >= self.lanes)).any()) or torch.unique(idx).numel() != idx.numel():
            raise ValueError('Duplicate or out-of-range lane ID')
        return idx

    def observe(self, lanes=None):
        idx = self._lane_indices(lanes)
        if bool((self.pose_indices[idx] < 0).any()):
            raise RuntimeError('Reset each requested lane before observing')
        return (self.rgb[self.history_pose_indices[idx]], self.rgb[self.goal_pose_indices[self.goal_indices[idx]]],
                self.allowed[idx])
