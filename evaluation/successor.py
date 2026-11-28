"""One-step successor ranking with the paper-policy STOP gate and fixed weights."""
from collections import OrderedDict
import torch
import math
import torch.nn.functional as F


def expected_omega(head, mu, sigma):
    """Exact E[linear(ReLU(linear(z)))] for a diagonal Gaussian z."""
    first, relu, last = head
    assert isinstance(relu, torch.nn.ReLU)
    m = F.linear(mu.double(), first.weight.double(), first.bias.double())
    sd = F.linear(sigma.double().square(), first.weight.double().square()).sqrt()
    t = m / sd.clamp_min(1e-14)
    pooled = m * torch.special.ndtr(t) + sd * torch.exp(-0.5*t.square()) / math.sqrt(2*math.pi)
    return F.linear(torch.where(sd > 0, pooled, m.relu()), last.weight.double(), last.bias.double())


class SuccessorPolicy:
    def __init__(self, model, room, cache, gate, batch_size):
        self.model = model
        self.room = room
        self.cache = cache
        self.goal_mu = gate.goal_mu
        self.omega = expected_omega(model.omega_head, gate.goal_mu, gate.goal_sigma)
        self.batch_size = batch_size
        self.memo = OrderedDict()
        self.moves = torch.arange(4)

    def act(self, proposed, lanes, goal_ids):
        moving = (proposed != 4).nonzero().flatten()
        if not moving.numel():
            return proposed
        src = lanes[moving]
        histories = self.room.history_pose_indices[src]
        keys = [tuple(row)+(int(g),) for row,g in zip(histories.tolist(),goal_ids[moving])]
        todo = {}
        for i,key in enumerate(keys):
            if key not in self.memo:
                todo[key] = i
        items = list(todo.items())
        for begin in range(0,len(items),96):
            part = items[begin:begin+96]
            idx = torch.tensor([i for _,i in part])
            orig = src[idx]
            n = len(idx)
            # Use independent shadow lanes for actual native transitions; only
            # the returned post-action history is permitted to score moves.
            sh = torch.arange(4*n) + self.batch_size
            room = self.room
            room.active[sh] = True
            room.steps[sh] = 0
            room.allowed[sh] = True
            room.pose_indices[sh] = room.pose_indices[orig].repeat_interleave(4)
            room.goal_indices[sh] = room.goal_indices[orig].repeat_interleave(4)
            room.history_pose_indices[sh] = room.history_pose_indices[orig].repeat_interleave(4,dim=0)
            _,done,timeout,_ = room.step(self.moves.repeat(n),lanes=sh)
            if done.any() or timeout.any(): raise RuntimeError('Unexpected terminal rehearsal')
            future = self.cache.get(room.history_pose_indices[sh])
            mu,_ = self.model.encode(future)
            gid = goal_ids[moving[idx]]
            _,psi = self.model._scene_and_successor(mu,self.goal_mu[gid].repeat_interleave(4,dim=0))
            values = (psi.double().reshape(n,4,-1)*self.omega[gid,None,:]).sum(-1)
            if not torch.isfinite(values).all(): raise RuntimeError('Nonfinite candidate value')
            for (key,_),v in zip(part,values):
                self.memo[key] = v.detach().clone()
            room.active[sh] = False
        values = torch.stack([self.memo[k] for k in keys])
        allowed = self.room.allowed[src,:4]
        assert allowed.any(dim=1).all()
        result=proposed.clone()
        result[moving]=values.masked_fill(~allowed,-torch.inf).argmax(1)
        while len(self.memo)>100000:
            self.memo.popitem(last=False)
        return result
