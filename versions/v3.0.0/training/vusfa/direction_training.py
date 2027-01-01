"""Readout-only supervision for turning and stopping, anchored to real far states."""
from copy import deepcopy

import torch
from torch.nn import functional as F


def _masked_logp(logits, allowed):
    logp = logits.masked_fill(~allowed, -torch.inf).log_softmax(-1)
    return logp.masked_fill(~allowed, 0.)


def _far_kl(reference_logp, mask, logits):
    p = reference_logp.exp() * mask
    return (p * (reference_logp - _masked_logp(logits, mask))).sum(-1).mean().clamp_min(0.)


def _triplet_loss(logits):
    """One left, one right, one aligned STOP; native masks are all legal."""
    labels = torch.tensor([2, 3, 4], device=logits.device).expand(len(logits), 3)
    five_way = F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1))
    signed = torch.stack((logits[:, 0, 2] - logits[:, 0, 3],
                          logits[:, 1, 3] - logits[:, 1, 2]), dim=1)
    return five_way + F.softplus(-signed).mean(), (signed > 0).all(1)


class TurnStopUpdate:
    """Preserve independent Adam state. Only the resulting final readout is published."""
    far_kl_limit = .002
    far_kl_weight = 16.
    anchor_count = 512
    audit_count = 256

    def __init__(self, model, learning_rate, batch_size, seed):
        self.readout = deepcopy(model.policy_head[2])
        self.optimizer = torch.optim.Adam(self.readout.parameters(), lr=learning_rate, eps=1e-5)
        self.batch_size = batch_size
        self.seed = seed
        self.steps = 0

    @torch.no_grad()
    def _features(self, model, pairs, batch):
        near = []
        for start in range(0, len(pairs), self.batch_size):
            stop = start + self.batch_size
            histories = torch.cat((pairs.state_rows[start:stop], pairs.stop_rows[start:stop, None]), 1)
            goals = pairs.goal_rows[start:stop, :1].expand(-1, 3).reshape(-1)
            hidden = model.policy_readout_features(pairs.features[histories.flatten(0, 1)],
                        pairs.features[goals, None, :].expand(-1, 4, -1))
            near.append(hidden.reshape(len(histories), 3, -1))
        near = torch.cat(near)
        ids = (batch['distance_before'].detach().cpu() > 1.).nonzero().flatten()
        rng = torch.Generator().manual_seed(self.seed + pairs.provenance['round'] * 104729)
        ids = ids[torch.randperm(len(ids), generator=rng)[:self.anchor_count+self.audit_count]]
        ids = ids.to(batch['state'].device)
        far = [model.policy_readout_features(batch['state'][i], batch['goal'][i])
               for i in ids.split(128) if len(i)]
        far = torch.cat(far) if far else near.new_empty((0, near.shape[-1]))
        audit_count = min(len(far) // 3, self.audit_count)
        return near, far, batch['allowed'][ids], len(far) - audit_count

    def update(self, model, pairs, batch):
        if pairs.stop_rows is None or 'distance_before' not in batch:
            raise ValueError('Turn/STOP supervision requires aligned histories and true rollout distances')
        head = model.policy_head[2]
        self.readout.load_state_dict(head.state_dict())
        near, far, masks, anchors = self._features(model, pairs, batch)
        with torch.no_grad():
            old_logits = head(far)
            reference = _masked_logp(old_logits, masks)
        loss_sum = correct = updates = 0
        # A rollout containing no distant observations cannot bound side effects.
        # Leave its PPO readout and independent optimizer untouched.
        if anchors:
            for h in near.split(self.batch_size):
                loss, both_correct = _triplet_loss(self.readout(h))
                kl = _far_kl(reference[:anchors], masks[:anchors], self.readout(far[:anchors]))
                total = loss + self.far_kl_weight * kl
                self.optimizer.zero_grad(set_to_none=True)
                total.backward()
                if not torch.isfinite(total) or any(not p.grad.isfinite().all() for p in self.readout.parameters()):
                    raise FloatingPointError('Non-finite turn/STOP auxiliary update')
                self.optimizer.step()
                self.steps += 1
                updates += 1
                correct += int(both_correct.sum())
                loss_sum += float(total.detach()) * len(h)
        self.optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            if not all(p.isfinite().all() for p in self.readout.parameters()):
                raise FloatingPointError('Non-finite turn/STOP readout')
            scale = 1. if anchors else 0.
            proposed_kl = 0.
            if anchors:
                target_logits = self.readout(far[:anchors])
                ref_logits = old_logits[:anchors]
                def kl_at(alpha):
                    return float(_far_kl(reference[:anchors], masks[:anchors],
                                          torch.lerp(ref_logits, target_logits, alpha)))
                proposed_kl = kl_at(1.)
                if proposed_kl > self.far_kl_limit:
                    # With fixed hidden features, readout interpolation is logit
                    # interpolation and KL(reference || candidate) is convex.
                    low, high = 0., 1.
                    for _ in range(15):
                        middle = (low + high) / 2.
                        if kl_at(middle) <= self.far_kl_limit:
                            low = middle
                        else:
                            high = middle
                    scale = low * .999
                for destination, proposal in zip(head.parameters(), self.readout.parameters()):
                    destination.lerp_(proposal, scale)
            actual = head(far)
            far_kl = None if not anchors else float(_far_kl(reference[:anchors], masks[:anchors], actual[:anchors]))
            audit_kl = (float(_far_kl(reference[anchors:], masks[anchors:], actual[anchors:]))
                        if len(far) > anchors else None)
            def turn_mass(logits):
                p = _masked_logp(logits, masks).exp()*masks
                return float(p[:anchors, 2:4].sum(-1).mean()) if anchors else None
            logits = head(near)
            near_loss, both = _triplet_loss(logits)
            choice = logits.argmax(-1)
            return dict(direction_loss=loss_sum / len(pairs) if updates else float(near_loss),
                        action_pair_near_count=len(pairs),
                        action_pair_near_correct_rate=correct / len(pairs) if updates else float(both.float().mean()),
                        direction_near_correct_rate_after=float(both.float().mean()),
                        direction_five_way_pair_rate_after=float(((choice[:, 0]==2)&(choice[:, 1]==3)).float().mean()),
                        direction_aligned_stop_rate_after=float((choice[:, 2]==4).float().mean()),
                        direction_learning_rate=self.optimizer.param_groups[0]['lr'],
                        direction_optimizer_steps=updates, total_direction_optimizer_steps=self.steps,
                        direction_far_anchor_count=anchors, direction_far_audit_count=len(far)-anchors,
                        direction_far_kl_proposed=proposed_kl, direction_far_kl_after=far_kl,
                        direction_far_audit_kl_after=audit_kl, direction_far_kl_limit=self.far_kl_limit,
                        direction_far_turn_mass_before=turn_mass(old_logits),
                        direction_far_turn_mass_after=turn_mass(actual), direction_aux_scale=scale)
