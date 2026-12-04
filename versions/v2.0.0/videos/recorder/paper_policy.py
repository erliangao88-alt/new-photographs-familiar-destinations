"""Frozen VUSFA evaluation with the two stochastic encodings described in §6.1.

The paper does not specify a refresh interval or a number of Monte Carlo
samples. Here each decision draws one state latent, one goal latent, and
one categorical action. Each episode carries its own three random streams.
"""

import numpy as np
import torch

from vusfa.rollout import masked_distribution


class PaperPolicy:
    @torch.inference_mode()
    def __init__(self, model, goal_features, seeds):
        if next(model.parameters()).device.type != "cpu" or model.training:
            raise ValueError("Expected a frozen CPU evaluation model in eval mode")
        self.model = model
        self.goal_mu, self.goal_sigma = model.encode(goal_features)
        self.state_rng = []
        self.goal_rng = []
        self.action_rng = []
        for seed in seeds:
            # Keep the *original* random action quantile stream unchanged.
            self.action_rng.append(np.random.default_rng(int(seed)))
            state_key, goal_key = np.random.SeedSequence(int(seed)).spawn(2)
            self.state_rng.append(np.random.default_rng(state_key))
            self.goal_rng.append(np.random.default_rng(goal_key))

    @torch.inference_mode()
    def probabilities(self, history, goal_ids, allowed, state_noise, goal_noise):
        """Evaluate supplied standard-normal draws. Zero draws recover mean inference."""
        state_mu, state_sigma = self.model.encode(history)
        sampled_state = state_mu + state_sigma * state_noise
        sampled_goal = self.goal_mu[goal_ids] + self.goal_sigma[goal_ids] * goal_noise
        scene, psi = self.model._scene_and_successor(sampled_state, sampled_goal)
        logits = self.model.policy_head(self.model.policy_inputs(scene, psi))
        return masked_distribution(logits, allowed).probs

    @torch.inference_mode()
    def act(self, history, goal_ids, allowed, lane_ids):
        ids = torch.as_tensor(lane_ids, dtype=torch.long).tolist()
        width = self.goal_mu.shape[-1]
        state_noise = torch.from_numpy(np.stack([
            self.state_rng[lane].standard_normal(width, dtype=np.float32) for lane in ids
        ]))
        goal_noise = torch.from_numpy(np.stack([
            self.goal_rng[lane].standard_normal(width, dtype=np.float32) for lane in ids
        ]))
        probs = self.probabilities(history, goal_ids, allowed, state_noise, goal_noise)
        if not torch.isfinite(probs).all():
            raise ValueError("Nonfinite policy distribution")
        cumulative = probs.double().cumsum(1)
        cumulative = cumulative / cumulative[:, -1:]
        quantiles = torch.tensor([self.action_rng[lane].random() for lane in ids], dtype=torch.float64)
        actions = (cumulative <= quantiles[:, None]).sum(1)
        if not allowed.gather(1, actions[:, None]).all():
            raise RuntimeError("A sampled action violated the environment mask")
        return actions, probs
