"""Source 6 information bottleneck for the synchronous kitchen experiment.

The upstream network concatenates the goal and state Gaussian parameters along
the batch axis and averages their KL to N(0,I) over samples and dimensions.
The legacy PPO class in vusfa.ppo hard-codes a goal-only dual prepass and final
measurement inside update(). This isolated variant keeps its optimizer update
order and objective implementation, and replaces those KL-dependent paths.
"""

import math

import torch

from vusfa.model import standard_normal_kl
from vusfa.ppo import PPO, _RoundActionPairs, joint_loss_terms, linear_learning_rate
from vusfa.rollout import behavior_forward, model_fingerprint, exploration_rates
from vusfa.update_diagnostics import UpdateDiagnostics


def encoded_kl_vectors(model, state, goal):
    """Per-sample KL sums over dimensions, kept separate for reporting."""
    state_kl = standard_normal_kl(*model.encode(state))
    goal_kl = standard_normal_kl(*model.encode(goal))
    return state_kl, goal_kl


def mixed_kl_per_sample(state_kl, goal_kl, feature_dim):
    return (state_kl + goal_kl) / (2 * feature_dim)


def source6_loss_terms(out, batch, indices, advantages, config, beta):
    state_kl = standard_normal_kl(out['mu_s'], out['sigma_s'])
    mixed = mixed_kl_per_sample(state_kl, out['kl'], out['mu_s'].shape[-1])
    # The PPO loss averages this per-sample tensor over the minibatch. Leave the
    # goal-only 'kl' from model.forward available to collection and other probes.
    return joint_loss_terms({**out, 'kl': mixed}, batch, indices, advantages, config, beta)


@torch.no_grad()
def post_update_constraint_metrics(model, batch, chunk_size):
    """Evaluate the entire rollout under the updated model, including a short last chunk."""
    size = len(batch['actions'])
    def parts(features):
        mean, scale = model.encode(features)
        variance = scale.square()
        mean_term = .5 * mean.square().sum(dim=-1)
        variance_term = .5 * (variance - torch.log(variance + 1.e-8) - 1).sum(dim=-1)
        return torch.stack((mean_term, variance_term), dim=1)

    chunks = []
    for start in range(0, size, chunk_size):
        idx = slice(start, start + chunk_size)
        chunks.append(torch.stack((parts(batch['state'][idx]), parts(batch['goal'][idx])), dim=1))
    # [sample, state/goal, Gaussian mean/variance]. The dual update and the
    # training loss still use the unmodified source-6 formula above.
    terms = torch.cat(chunks).cpu()
    state_mean, goal_mean = terms.sum(dim=2).mean(dim=0).tolist()
    mean_term, variance_term = (terms.mean(dim=(0, 1)) / model.feature_dim).tolist()
    mixed_mean = mixed_kl_per_sample(state_mean, goal_mean, model.feature_dim)
    if not math.isfinite(mixed_mean):
        raise FloatingPointError('Non-finite post-update state/goal KL')
    result = dict(post_update_mixed_kl=mixed_mean, post_update_goal_kl_nats=goal_mean,
                  post_update_state_kl_nats=state_mean, post_update_mixed_kl_mean_term=mean_term,
                  post_update_mixed_kl_variance_term=variance_term)
    if 'goal_index' in batch:
        goal_ids = batch['goal_index'].detach().cpu().view(-1)
        values = terms[:, 1].sum(dim=1)
        result['post_update_goal_kl_by_id'] = {
            str(g): float(values[goal_ids == g].mean()) for g in torch.unique(goal_ids).tolist()
        }
    return result


class Source6Diagnostics(UpdateDiagnostics):
    """Use an unambiguous component name for the mixed KL gradient in the JSON log."""
    def _write(self, filename, record):
        if filename == 'detailed_loss.jsonl':
            components = dict(record['components'])
            components['mixed_kl'] = components.pop('goal_kl')
            record = {**record, 'components': components}
        super()._write(filename, record)


class Source6PPO(PPO):
    """One non-negative, shared beta; one dual step per committed PPO optimizer step."""
    def __init__(self, model, config, *, total_environment_steps):
        if (config['kl_scope'] != 'state_and_goal' or
                config['kl_reduction'] != 'sample_and_latent_mean' or
                config['dual_update'] != 'per_optimizer_step' or
                config['information_capacity'] != 0.2 or config['dual_learning_rate'] != 1e-6):
            raise ValueError('Source 6 KL requires the mixed mean, capacity 0.2, dual step 1e-6')
        super().__init__(model, config, total_environment_steps=total_environment_steps)
        self.objective_version += 6000
        if config.get('direction_objective') == 'route_set':
            if self.direction is not None or config.get('direction_learning_rate', 0) != 0:
                raise ValueError('Route supervision uses only the shared PPO optimizer')
            if not config.get('action_pair_count_per_round') or model.policy_output_activation != 'linear':
                raise ValueError('Route supervision requires a label budget and five linear policy scores')
            self.objective_version = 6007

    def update(self, batch, expected_fingerprint=None, *, action_pairs=None):
        cfg, model = self.config, self.model
        model.train()
        size = len(batch['actions'])
        if size == 0:
            raise ValueError('Cannot update an empty rollout')
        pair_count = cfg.get('action_pair_count_per_round', 0)
        supplied_count = 0 if action_pairs is None else len(action_pairs)
        pair_round = None
        batches_per_pass = math.ceil(size / cfg['minibatch_size'])
        if cfg.get('direction_objective') == 'route_set':
            from .route_loss import RoundRouteLoss
            if supplied_count != pair_count:
                raise ValueError(f'Expected {pair_count} route examples, got {supplied_count}')
            pair_round = RoundRouteLoss(action_pairs, batches_per_pass, cfg['ppo_epochs'],
                                        cfg['action_pair_loss_coefficient'])
        elif self.direction is not None:
            from vusfa.action_pairs import StageActionPairs
            if not isinstance(action_pairs, StageActionPairs):
                raise ValueError('Independent direction training requires stage-specific pair streams')
            half = pair_count // 2
            if len(action_pairs.near) != half or action_pairs.near.kind != 'near':
                raise ValueError('Invalid near direction pair budget')
            if len(action_pairs.active_goal_ids) > 1:
                if action_pairs.far is None or action_pairs.far.kind != 'far' or len(action_pairs.far) != half:
                    raise ValueError('Invalid far goal swap pair budget')
                # In the previous mixed objective only half the pairs were far.
                pair_round = _RoundActionPairs(action_pairs.far, batches_per_pass,
                                               cfg['ppo_epochs'], .5 * cfg['action_pair_loss_coefficient'])
            elif action_pairs.far is not None:
                raise ValueError('Cannot use far goal swaps with one training goal')
        else:
            if supplied_count != pair_count:
                raise ValueError(f'Expected {pair_count} action pairs, got {supplied_count}')
            if pair_count:
                pair_round = _RoundActionPairs(action_pairs, batches_per_pass,
                                               cfg['ppo_epochs'], cfg['action_pair_loss_coefficient'])
        if expected_fingerprint and model_fingerprint(model) != expected_fingerprint:
            raise RuntimeError('Rollout policy mismatch: model fingerprint changed before update')
        adv = batch['advantages'].clone()
        if cfg['normalize_advantages'] and size > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        # Reject stale behavior before mutating beta, the optimizer or its LR.
        initial_logp_error, consistency_retries = 0., 0
        rollout_mixed_sum = 0.
        # Replay original chunks, including short chunks at each time step;
        # never merge adjacent time steps merely because the rollout is flat.
        if 'behavior_chunk' in batch:
            chunk_ids = batch['behavior_chunk']
            boundaries = [0] + (chunk_ids[1:] != chunk_ids[:-1]).nonzero().flatten().add(1).cpu().tolist() + [size]
            chunks = [slice(a, b) for a, b in zip(boundaries[:-1], boundaries[1:])]
        else:  # Handcrafted test batches without collection metadata.
            chunk_size = cfg.get('policy_forward_batch_size', cfg['microbatch_size'])
            chunks = [slice(begin, begin + chunk_size) for begin in range(0, size, chunk_size)]
        with torch.no_grad():
            for idx in chunks:
                out, log_probs, _ = behavior_forward(model, batch['state'][idx], batch['goal'][idx],
                                                   batch['epsilon'][idx], batch['allowed'][idx],
                                                   *exploration_rates(cfg))
                state_kl = standard_normal_kl(out['mu_s'], out['sigma_s'])
                mixed = mixed_kl_per_sample(state_kl, out['kl'], model.feature_dim)
                rollout_mixed_sum += float(mixed.sum())
                del out
                fresh = log_probs.gather(1, batch['actions'][idx, None]).squeeze(1)
                error = float((fresh - batch['old_logp'][idx]).abs().max())
                if not math.isfinite(error):
                    raise FloatingPointError('Non-finite behavior log probability')
                if error > 1e-5:
                    consistency_retries += 1
                    _, retry_logp, _ = behavior_forward(model, batch['state'][idx], batch['goal'][idx],
                                                        batch['epsilon'][idx], batch['allowed'][idx],
                                                        *exploration_rates(cfg))
                    fresh = retry_logp.gather(1, batch['actions'][idx, None]).squeeze(1)
                    error = float((fresh - batch['old_logp'][idx]).abs().max())
                    if not math.isfinite(error):
                        raise FloatingPointError('Non-finite behavior log probability on retry')
                initial_logp_error = max(initial_logp_error, error)
        if initial_logp_error > 1e-5:
            raise RuntimeError(f'Rollout policy mismatch before update: {initial_logp_error}')

        learning_rate = linear_learning_rate(cfg['learning_rate'], self.completed_environment_steps,
                                            self.total_environment_steps)
        for group in self.optimizer.param_groups:
            group['lr'] = learning_rate
        beta_start = self.beta
        totals = {}
        updates, clipped, max_norm, seen, current_kl_sum = 0, 0, 0., 0, 0.
        diagnostics = self.diagnostics
        if diagnostics is not None:
            diagnostics.begin_round(environment_steps=self.completed_environment_steps,
                expected_updates=cfg['ppo_epochs'] * math.ceil(size/cfg['minibatch_size']))
        coverage = torch.zeros(size, device=batch['actions'].device, dtype=torch.int64)
        for epoch in range(cfg['ppo_epochs']):
            permutation = torch.randperm(size, device=adv.device)
            for begin in range(0, size, cfg['minibatch_size']):
                indices = permutation[begin:begin+cfg['minibatch_size']]
                # Dual-before-primal with current theta, over the complete minibatch.
                # Do not use old_kl or count accumulation microbatches as dual steps.
                current_kl = 0.
                with torch.no_grad():
                    for offset in range(0, len(indices), cfg['microbatch_size']):
                        idx = indices[offset:offset+cfg['microbatch_size']]
                        state_kl, goal_kl = encoded_kl_vectors(model, batch['state'][idx], batch['goal'][idx])
                        mixed = mixed_kl_per_sample(state_kl, goal_kl, model.feature_dim)
                        current_kl += float(mixed.sum()) / len(indices)
                if not math.isfinite(current_kl):
                    raise FloatingPointError('Non-finite current state/goal KL')
                beta_candidate = max(0., self.beta + cfg['dual_learning_rate'] *
                                     (current_kl - cfg['information_capacity']))
                if not math.isfinite(beta_candidate):
                    raise FloatingPointError('Non-finite beta')
                diagnostic_token = None
                if diagnostics is not None:
                    diagnostic_token = diagnostics.before_update(model, self.optimizer, batch, indices, adv,
                        cfg, beta_candidate, epoch=epoch+1, minibatch=begin//cfg['minibatch_size']+1,
                        update_index=updates+1, global_optimizer_step=self.optimizer_steps+1,
                        loss_function=source6_loss_terms)
                self.optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(indices), cfg['microbatch_size']):
                    idx = indices[offset:offset+cfg['microbatch_size']]
                    out = model(batch['state'][idx], batch['goal'][idx], epsilon=batch['epsilon'][idx])
                    loss, values = source6_loss_terms(out, batch, idx, adv, cfg, beta_candidate)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Non-finite joint VUSFA-PPO loss')
                    (loss * (len(idx)/len(indices))).backward()
                    for key, val in values.items():
                        totals[key] = totals.get(key, 0.) + float(val.detach()) * len(idx)
                    coverage[idx] += 1
                    seen += len(idx)
                if pair_round is not None:
                    pair_value = pair_round.backward(model, updates)
                    totals['weighted_action_pair_loss'] = totals.get('weighted_action_pair_loss', 0.) + pair_value * len(indices)
                    totals['total_loss'] += pair_value * len(indices)
                    if diagnostic_token is not None:
                        diagnostic_token['meta']['weighted_action_pair_loss'] = pair_value
                if diagnostics is not None:
                    diagnostics.capture_gradients(model, diagnostic_token)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_grad_norm'],
                                                      error_if_nonfinite=True)
                norm_value = float(norm)
                clipped += norm_value > cfg['max_grad_norm']
                max_norm = max(max_norm, norm_value)
                self.optimizer.step()
                if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
                    raise FloatingPointError('Non-finite model parameters after update')
                self.beta = beta_candidate
                self.optimizer_steps += 1
                self.dual_updates += 1
                current_kl_sum += current_kl * len(indices)
                updates += 1
                if diagnostics is not None:
                    diagnostics.after_update(model, self.optimizer, batch, diagnostic_token,
                        gradient_norm=norm_value, max_gradient_norm=cfg['max_grad_norm'])
                    del diagnostic_token
        if not bool((coverage == cfg['ppo_epochs']).all()):
            raise AssertionError('Every collected sample must be used exactly ppo_epochs times')
        pair_metrics = pair_round.metrics() if pair_round is not None else {}
        if self.direction is not None:
            # All old-policy reuse is finished. The next rollout uses the updated readout.
            if cfg.get('direction_objective') == 'turn_stop_far_anchor':
                direction_metrics = self.direction.update(model, action_pairs.near, batch)
            else:
                direction_metrics = self.direction.update(model, action_pairs.near)
            far_count = pair_metrics.get('action_pair_far_count', 0)
            far_loss = pair_metrics.get('action_pair_loss', 0.)
            near_count = len(action_pairs.near)
            pair_metrics.setdefault('action_pair_far_count', 0)
            pair_metrics.setdefault('action_pair_far_correct_rate', None)
            pair_metrics.update(direction_metrics,
                                action_pair_count=far_count + near_count,
                                action_pair_loss=(far_count * far_loss + near_count * direction_metrics['direction_loss'])
                                                 / (far_count + near_count))
            totals.setdefault('weighted_action_pair_loss', 0.)
        post_metrics = post_update_constraint_metrics(model, batch, cfg['microbatch_size'])
        self.completed_environment_steps += size
        diagnostic_metrics = diagnostics.finish_round() if diagnostics is not None else {}
        return {**{key: val / seen for key, val in totals.items()}, **diagnostic_metrics,
                **pair_metrics,
                'optimizer_steps': updates, 'total_optimizer_steps': self.optimizer_steps,
                'dual_updates': updates, 'total_dual_updates': self.dual_updates,
                'gradient_clips': clipped, 'max_gradient_norm': max_norm,
                'beta': self.beta, 'beta_start': beta_start,
                'current_mixed_kl_before_updates': current_kl_sum / seen,
                'rollout_mixed_kl_before_update': rollout_mixed_sum / size,
                **post_metrics,
                'learning_rate': learning_rate,
                'next_learning_rate': linear_learning_rate(cfg['learning_rate'],
                    self.completed_environment_steps, self.total_environment_steps),
                'sample_reuse_min': int(coverage.min()), 'sample_reuse_max': int(coverage.max()),
                'initial_logp_max_error': initial_logp_error,
                'consistency_retries': consistency_retries}

