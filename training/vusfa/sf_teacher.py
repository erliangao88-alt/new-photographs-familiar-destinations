"""Slowly updated encoder and successor head for the SF regression targets."""
from copy import deepcopy
from math import isfinite

import torch
from torch import nn


class SFTargetTeacher(nn.Module):
    def __init__(self, online, tau: float):
        super().__init__()
        if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not isfinite(tau) or not 0 < tau <= 1:
            raise ValueError('sf_target_tau must be finite and in (0, 1]')
        self.tau = float(tau)
        self.encoder = deepcopy(online.encoder)
        self.fusion = deepcopy(online.fusion)
        self.scene = deepcopy(online.scene)
        self.psi_head = deepcopy(online.psi_head)
        self.sf_units = deepcopy(online.sf_units)
        self.register_buffer('updates', next(online.parameters()).new_zeros((), dtype=torch.int64))
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, next_state, goal):
        phi, _ = self.encoder(next_state.flatten(1)).chunk(2, dim=-1)
        goal_mean, _ = self.encoder(goal.flatten(1)).chunk(2, dim=-1)
        scene = self.scene(self.fusion(torch.cat((phi, goal_mean), dim=-1)))
        return self.sf_units.feature(phi), self.sf_units.successor(self.psi_head(scene))

    @torch.no_grad()
    def update(self, online):
        """Apply one round's EMA to all trainable layers used by the SF target."""
        online_params = dict(online.named_parameters())
        for name, target in self.named_parameters():
            target.lerp_(online_params[name], self.tau)
        self.updates.add_(1)
