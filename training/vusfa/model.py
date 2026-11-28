"""VUSFA (2019) shared variational encoder and successor-dependent policy.

Paper Figure 1 / Section 6 take precedence over the repository's single-frame
experiments: four ResNet frames and a fully shared FC512 -> FC1024 encoder.
The state-only extra FC in source 6/7 is deliberately omitted. The signed sigma
and linear SF/omega heads follow source 6. Archived configurations retain their
ReLU policy output; the linear policy uses signed action scores. The information
constraint applies only to the goal distribution, with a full-vector KL.
The direct SF-to-policy edge is detached; the shared scene path still receives
policy gradients. The optional SF regression path stops at the shared visual
encoder, keeping the value and policy paths intact.
"""
from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn


class SFUnits(nn.Module):
    """Fixed units shared by the online model, EMA teacher and actor readouts."""
    def __init__(self, config):
        super().__init__()
        mode = config.get("sf_scale_mode", "legacy")
        if mode not in ("legacy", "bounded_v1"):
            raise ValueError(f"Unknown SF scale mode: {mode}")
        self.bounded = mode == "bounded_v1"
        if self.bounded:
            gamma = float(config["gamma"])
            if not 0 < gamma < 1:
                raise ValueError("Bounded SF requires a discount strictly between zero and one")
            self.psi_cap = 1.0 / (1.0 - gamma)
            self.feature_scale = float(config["sf_feature_input_scale"])
            self.scene_cap = float(config["actor_scene_norm_cap"])
            self.actor_psi_cap = float(config["actor_psi_norm_cap"])
            if not all(math.isfinite(x) and x > 0 for x in
                       (self.feature_scale, self.scene_cap, self.actor_psi_cap)):
                raise ValueError("Fixed SF and actor scales must be finite and positive")

    @staticmethod
    def limit(x, radius):
        # Accumulate in FP32 even when a caller uses reduced precision.
        y = x if x.dtype == torch.float64 else x.float()
        scaled_norm = torch.linalg.vector_norm(y / radius, dim=-1, keepdim=True)
        return (y / torch.hypot(torch.ones_like(scaled_norm), scaled_norm)).to(x.dtype)

    def feature(self, raw):
        if self.bounded:
            return self.limit(raw / self.feature_scale, 1.0)
        return raw

    def successor(self, raw):
        return self.limit(raw, self.psi_cap) if self.bounded else raw

    def actor(self, scene, psi):
        if self.bounded:
            scene = self.limit(scene, self.scene_cap)
            psi = self.limit(psi, self.actor_psi_cap)
        return torch.cat((scene, psi), dim=-1)


def standard_normal_kl(mu: Tensor, sigma: Tensor) -> Tensor:
    """KL to N(0, I), summed over latent dimensions for each sample.

    The released encoder emits signed scales; squaring them gives variances.
    Keep the source's log epsilon, and leave batch averaging to the caller.
    """
    variance = sigma.square()
    return 0.5 * (mu.square() + variance - torch.log(variance + 1e-8) - 1).sum(dim=-1)


class VUSFAModel(nn.Module):
    """One-scene VUSFA core; optimization and the dual update live in PPO.

    Inputs are chronological [batch, 4, 2048] frozen ResNet features. The goal
    image is repeated four times by the caller. Optional epsilon [batch, 512]
    makes goal reparameterization repeatable across PPO reuse passes. Passing
    zeros requests the goal mean. Policy/SF always consume deterministic means.

    ``sigma_*`` are unconstrained signed scales, as in the released source;
    their squared values define the variances. ``kl`` sums the goal KL over
    all 512 latent dimensions per sample. ``bottleneck`` averages those values
    over the batch and subtracts capacity (default 0.2 nats per goal vector).
    The state distribution is not directly regularized by this constraint.
    """

    def __init__(self, config: Mapping | None = None):
        super().__init__()
        config = dict(config or {})
        self.history_frames = int(config.get("history_frames", 4))
        self.feature_dim = 512
        self.action_size = int(config.get("action_size", 5))
        self.sf_units = SFUnits(config)
        self.information_capacity = float(config.get("information_capacity", 0.2))
        self.sf_detach_encoder = config.get("sf_detach_encoder", False)
        if type(self.sf_detach_encoder) is not bool:
            raise ValueError("sf_detach_encoder must be a boolean")
        if self.history_frames != 4:
            raise ValueError("Paper VUSFA requires four history frames")
        if self.action_size != 5:
            raise ValueError("The authorized local adapter has exactly five actions")
        # nn.Linear defaults reproduce the source's U[-1/sqrt(fan_in), +...]
        # initialization for both weights and biases.
        self.encoder = nn.Sequential(
            nn.Linear(4 * 2048, 512), nn.ReLU(), nn.Linear(512, 1024)
        )
        self.fusion = nn.Sequential(nn.Linear(1024, 512), nn.ReLU())
        self.scene = nn.Sequential(nn.Linear(512, 512), nn.ReLU())
        self.psi_head = nn.Linear(512, 512)
        self.omega_head = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 512)
        )
        self.policy_output_activation = config.get("policy_output_activation", "relu")
        self.policy_head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 5))
        if self.policy_output_activation == "relu":
            self.policy_head.append(nn.ReLU())
        elif self.policy_output_activation != "linear":
            raise ValueError("policy_output_activation must be linear or relu")

    def encode(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """The SAME encoder is called for observations and repeated goals."""
        if features.ndim != 3 or tuple(features.shape[1:]) != (4, 2048):
            raise ValueError(f"Expected [B,4,2048] features, got {tuple(features.shape)}")
        return self.encoder(features.flatten(1)).chunk(2, dim=-1)

    def goal_kl(self, goal_features: Tensor) -> Tensor:
        """Current goal-only KL for a dual prepass, with caller-controlled autograd."""
        mu_g, sigma_g = self.encode(goal_features)
        return standard_normal_kl(mu_g, sigma_g)

    def _scene_and_successor(self, mu_s: Tensor, mu_g: Tensor) -> tuple[Tensor, Tensor]:
        scene = self.scene(self.fusion(torch.cat((mu_s, mu_g), dim=-1)))
        return scene, self.sf_units.successor(self.psi_head(scene))

    def policy_inputs(self, scene, psi):
        return self.sf_units.actor(scene, psi)

    def immediate_features(self, state_mean):
        return self.sf_units.feature(state_mean)

    @torch.no_grad()
    def policy_readout_features(self, state: Tensor, goal: Tensor) -> Tensor:
        """Fixed policy features for the readout-only auxiliary update."""
        if self.policy_output_activation != "linear":
            raise ValueError("Paired direction supervision requires linear policy scores")
        mu_s, _ = self.encode(state)
        mu_g, _ = self.encode(goal)
        scene, psi = self._scene_and_successor(mu_s, mu_g)
        return self.policy_head[1](self.policy_head[0](self.policy_inputs(scene, psi)))

    def paired_logits(self, state: Tensor, goal: Tensor) -> Tensor:
        """Use the policy's own scores and train only the final linear readout."""
        return self.policy_head[2](self.policy_readout_features(state, goal))

    def forward(
        self, state_features: Tensor, goal_features: Tensor, epsilon: Tensor | None = None
    ) -> dict[str, Tensor]:
        if state_features.shape != goal_features.shape:
            raise ValueError("State and goal feature batches must have the same shape")
        mu_s, sigma_s = self.encode(state_features)
        mu_g, sigma_g = self.encode(goal_features)
        if epsilon is None:
            epsilon = torch.randn_like(mu_g)
        elif epsilon.shape != mu_g.shape:
            raise ValueError(f"Expected epsilon shape {tuple(mu_g.shape)}, got {tuple(epsilon.shape)}")
        z_g = mu_g + sigma_g * epsilon
        scene, psi = self._scene_and_successor(mu_s, mu_g)
        omega = self.omega_head(z_g)
        logits = self.policy_head(self.policy_inputs(scene, psi.detach()))
        value = (psi * omega).sum(dim=-1)
        kl = standard_normal_kl(mu_g, sigma_g)
        output = {
            "mu_s": mu_s, "sigma_s": sigma_s, "mu_g": mu_g, "sigma_g": sigma_g,
            "psi": psi, "omega": omega, "value": value, "logits": logits,
            "kl": kl, "bottleneck": kl.mean() - self.information_capacity,
            "goal_kl_per_dim": kl / self.feature_dim,
        }
        if self.sf_detach_encoder and torch.is_grad_enabled():
            # Same features, weights and numerical prediction. Only SF regression
            # uses this graph; V still differentiates through the original psi.
            _, output["sf_prediction"] = self._scene_and_successor(mu_s.detach(), mu_g.detach())
        return output
