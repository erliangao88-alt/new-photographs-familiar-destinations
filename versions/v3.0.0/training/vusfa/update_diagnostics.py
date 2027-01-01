"""Read-only diagnostics for the historical PPO update, never a training objective.

Activation/loss probes use at most 128 existing minibatch samples and their
stored epsilon. Parameter, actual gradient, delta and Adam summaries cover all
trainable tensors. No random draw, backward(), optimizer step, or .grad write
is performed here. Exact rollout tensors and full update_order are archived by
the caller; JSON records point to those samples and hash the unchanged epsilon.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .rollout import masked_distribution, exploration_rates


def _group(name):
    return name.split('.', 1)[0]


def _numbers(values):
    """One device-to-host transfer for a set of scalar diagnostic results."""
    if not values:
        return {}
    keys = list(values)
    data = torch.stack([values[key].detach().float().reshape(()) for key in keys]).cpu().tolist()
    return {key: float(value) if math.isfinite(value) else None for key, value in zip(keys, data)}


def _tensor_stats(value):
    value = value.detach().float()
    return _numbers(dict(mean=value.mean(), std=value.std(unbiased=False),
        min=value.min(), max=value.max(), l2=value.norm()))


def _named_norms(named_values):
    tensors, group_squares = {}, {}
    for name, value in named_values:
        if value is None:
            continue
        squared = value.detach().float().square().sum()
        tensors[name] = squared.sqrt()
        group = _group(name)
        group_squares[group] = group_squares.get(group, 0.) + squared
    groups = {name: value.sqrt() for name, value in group_squares.items()}
    if group_squares:
        groups['total'] = torch.stack(list(group_squares.values())).sum().sqrt()
    return dict(parameters=_numbers(tensors), groups=_numbers(groups))


def _dot(first, second):
    terms = [(a*b).sum() for a, b in zip(first, second) if a is not None and b is not None]
    return torch.stack(terms).sum() if terms else None


class UpdateDiagnostics:
    """Attach optionally as learner.diagnostics; disabled unless explicitly attached."""
    schema_version = 2

    def __init__(self, output_dir, sample_limit=128):
        if type(sample_limit) is not int or not 1 <= sample_limit <= 128:
            raise ValueError('Diagnostic sample_limit must be an integer in [1, 128]')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sample_limit = sample_limit
        self.round_number = 0
        self.update_order = []
        self._seconds = 0.
        self._rows = []

    def _write(self, filename, record):
        with (self.output_dir / filename).open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()

    def begin_round(self, *, environment_steps, expected_updates):
        self.round_number += 1
        self.update_order = []
        self._rows = []
        self._seconds = 0.
        self._environment_steps = int(environment_steps)
        self._expected_updates = int(expected_updates)

    def _forward(self, model, batch, indices):
        capture = {}
        hooks = [model.omega_head[0].register_forward_hook(
            lambda _module, _inputs, output: capture.__setitem__('omega_pre', output)),
            model.policy_head[2].register_forward_hook(
            lambda _module, _inputs, output: capture.__setitem__('policy_pre', output))]
        try:
            out = model(batch['state'][indices].contiguous(), batch['goal'][indices].contiguous(),
                        epsilon=batch['epsilon'][indices].contiguous())
        finally:
            for hook in hooks:
                hook.remove()
        capture['z_g'] = out['mu_g'] + out['sigma_g'] * batch['epsilon'][indices]
        return out, capture

    def _probe_stats(self, out, capture, batch, indices, pure, behavior, output_relu):
        stats = {'omega_preactivation': _tensor_stats(capture['omega_pre']),
                 'policy_preactivation': _tensor_stats(capture['policy_pre'])}
        for name in ('mu_s', 'sigma_s', 'mu_g', 'sigma_g', 'psi', 'omega'):
            stats[name + '_norm'] = _tensor_stats(out[name].norm(dim=-1))
        omega_pre, policy_pre = capture['omega_pre'], capture['policy_pre']
        inactive = policy_pre <= 0 if output_relu else torch.zeros_like(policy_pre, dtype=torch.bool)
        stats.update(_numbers(dict(
            omega_all_closed_fraction=(omega_pre <= 0).all(-1).float().mean(),
            omega_inactive_element_fraction=(omega_pre <= 0).float().mean(),
            omega_mean_active_units=(omega_pre > 0).sum(-1).float().mean(),
            policy_all_closed_fraction=inactive.all(-1).float().mean(),
            policy_inactive_element_fraction=inactive.float().mean())))
        stats['policy_output_relu'] = output_relu
        stats['policy_action_inactive_fraction'] = inactive.float().mean(0).cpu().tolist()
        stats['action_raw_logit_mean'] = policy_pre.mean(0).tolist()
        stats['action_raw_logit_min'] = policy_pre.amin(0).tolist()
        stats['action_raw_logit_max'] = policy_pre.amax(0).tolist()
        stats['action_raw_nonpositive_fraction'] = (policy_pre <= 0).float().mean(0).tolist()
        stats['action_pure_probabilities'] = pure.probs.mean(0).tolist()
        stats['action_behavior_probabilities'] = behavior.probs.mean(0).tolist()
        residual = out['value'] - batch['returns'][indices]
        false = torch.zeros(len(indices), dtype=torch.bool, device=residual.device)
        terminated = batch['terminated'][indices].bool() if 'terminated' in batch else false
        truncated = batch['truncated'][indices].bool() if 'truncated' in batch else false
        masks = dict(all=torch.ones_like(false), ordinary=~(terminated | truncated),
                     terminated=terminated, timeout=truncated)
        if 'success' in batch:
            success = batch['success'][indices].bool()
            masks.update(success=success, failed_terminal=terminated & ~success)
        if 'hit' in batch:
            masks['failed_movement'] = batch['hit'][indices].bool()
        for action in range(out['logits'].shape[-1]):
            masks[f'action_{action}'] = batch['actions'][indices] == action
        strata = {}
        for name, mask in masks.items():
            count = int(mask.sum())
            strata[name] = dict(count=count)
            if count:
                err = residual[mask]
                strata[name].update(_numbers(dict(bias=err.mean(), mae=err.abs().mean(),
                    mse=err.square().mean(), value=out['value'][mask].mean(),
                    target=batch['returns'][indices][mask].mean())))
        stats['value_residual_strata'] = strata
        stats['success_metadata_available'] = 'success' in batch
        return stats

    @torch.no_grad()
    def _adam_stats(self, optimizer, named_parameters):
        first, second, steps = [], [], {}
        for name, parameter in named_parameters:
            state = optimizer.state.get(parameter, {})
            if 'exp_avg' in state:
                first.append((name, state['exp_avg']))
                second.append((name, state['exp_avg_sq']))
                step = state.get('step', 0)
                steps[name] = int(step.item()) if isinstance(step, torch.Tensor) else int(step)
        return dict(first_moment=_named_norms(first), second_moment=_named_norms(second), steps=steps)

    def _decompose(self, model, batch, indices, advantages, cfg, beta, loss_function, meta):
        """Separate gradients on a diagnostic graph; existing parameter .grad is untouched."""
        with torch.enable_grad():
            out, capture = self._forward(model, batch, indices)
            _, values = loss_function(out, batch, indices, advantages, cfg, beta)
            named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
            params = tuple(p for _, p in named)
            a = capture['omega_pre']
            # A scalar Jacobian probe measures how an infinitesimal NEGATIVE raw
            # loss gradient would move mean preactivation. This is NOT Adam's step.
            pre_jacobian = torch.autograd.grad(a.mean(), params, retain_graph=True, allow_unused=True)
            losses = dict(policy=values['policy_loss'], value=values['weighted_value_loss'],
                successor=values['weighted_successor_loss'],
                entropy=-cfg['entropy_coefficient']*values['entropy'],
                goal_kl=values['weighted_bottleneck_loss'])
            gradients, records = {}, {}
            for position, (name, loss) in enumerate(losses.items()):
                result = torch.autograd.grad(loss, (*params, a),
                    retain_graph=position < len(losses)-1, allow_unused=True)
                gradients[name] = tuple(None if g is None else g.detach() for g in result[:-1])
                grad_a = result[-1]
                record = dict(weighted_loss=float(loss.detach()),
                    gradient=_named_norms((n, g) for (n, _), g in zip(named, gradients[name])),
                    direct_omega_preactivation_gradient=None if grad_a is None else _tensor_stats(grad_a))
                per_group = {}
                for (parameter_name, _), grad, jac in zip(named, gradients[name], pre_jacobian):
                    if grad is not None and jac is not None:
                        group = _group(parameter_name)
                        per_group[group] = per_group.get(group, 0.) - (grad*jac).sum()
                record['negative_raw_gradient_mean_preactivation_direction'] = _numbers(per_group)
                records[name] = record
            joint = tuple(sum((grads[i] for grads in gradients.values() if grads[i] is not None),
                              torch.zeros_like(p)) for i, p in enumerate(params))
            norm_squared = _dot(joint, joint)
            denominator = norm_squared.clamp_min(1e-30)
            for name, gradients_for_loss in gradients.items():
                projection = _dot(gradients_for_loss, joint)
                records[name]['joint_gradient_directional_share'] = (
                    0. if projection is None else float(projection/denominator))
            result = {**meta, 'components': records,
                'joint_probe_gradient': _named_norms((name, g) for (name, _), g in zip(named, joint)),
                'direction_scope': 'infinitesimal negative raw loss gradient; not clipped or Adam-preconditioned',
                'probe_scope': 'bounded subset; actual training minibatch gradient is logged separately'}
        self._write('detailed_loss.jsonl', result)

    def before_update(self, model, optimizer, batch, indices, advantages, cfg, beta, *,
                      epoch, minibatch, update_index, global_optimizer_step, loss_function):
        started = time.perf_counter()
        self.update_order.append(indices.detach().to(device='cpu', dtype=torch.long).clone())
        probe = indices[:self.sample_limit].detach().clone()
        epsilon = batch['epsilon'][probe].detach().contiguous().cpu()
        meta = dict(schema_version=self.schema_version, round=self.round_number,
            global_optimizer_step=int(global_optimizer_step), epoch=int(epoch), minibatch=int(minibatch),
            update_index=int(update_index), minibatch_size=len(indices), probe_size=len(probe),
            probe_indices=probe.cpu().tolist(),
            epsilon_sha256=hashlib.sha256(epsilon.numpy().tobytes()).hexdigest(),
            epsilon_source='unchanged exact rollout epsilon at probe_indices',
            environment_steps_before_round=self._environment_steps, beta=float(beta))
        if cfg.get('action_pair_count_per_round', 0):
            auxiliary = ('route-set supervision of both policy-head layers'
                         if cfg.get('direction_objective') == 'route_set'
                         else 'paired readout supervision')
            meta['loss_component_scope'] = (
                'components and joint_probe_gradient cover rollout objectives only; '
                f'actual gradient_preclip includes {auxiliary}')
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        with torch.no_grad():
            out, capture = self._forward(model, batch, probe)
            allowed = batch['allowed'][probe]
            epsilon_mix = exploration_rates(cfg)
            pure = masked_distribution(out['logits'], allowed)
            behavior = masked_distribution(out['logits'], allowed, *epsilon_mix) if any(epsilon_mix) else pure
            output_relu = isinstance(model.policy_head[-1], torch.nn.ReLU)
            token = dict(meta=meta, probe=probe,
                parameters={name: p.detach().clone() for name, p in named},
                first_moments={name: optimizer.state[p]['exp_avg'].detach().clone()
                    for name, p in named if 'exp_avg' in optimizer.state.get(p, {})},
                outputs={key: value.detach() for key, value in out.items()},
                capture={key: value.detach() for key, value in capture.items()},
                epsilon_mix=epsilon_mix, output_relu=output_relu,
                pre=self._probe_stats(out, capture, batch, probe, pure, behavior, output_relu),
                adam_pre=self._adam_stats(optimizer, named))
            if cfg.get('compare_update_policy', True):
                token['probabilities'] = behavior.probs.detach()
                token['log_probabilities'] = behavior.logits.detach()
                token['pre']['policy_mean_probabilities'] = token['pre']['action_behavior_probabilities']
        if update_index in (1, self._expected_updates):
            self._decompose(model, batch, probe, advantages, cfg, beta, loss_function, meta)
        self._seconds += time.perf_counter()-started
        return token

    @torch.no_grad()
    def capture_gradients(self, model, token):
        started = time.perf_counter()
        token['gradient_preclip'] = _named_norms((name, p.grad) for name, p in model.named_parameters())
        head = model.policy_head[2]
        token['action_weight_gradient_l2_preclip'] = (
            head.weight.grad.norm(dim=1).tolist() if head.weight.grad is not None else None)
        token['action_bias_gradient_preclip'] = head.bias.grad.tolist() if head.bias.grad is not None else None
        self._seconds += time.perf_counter()-started

    @torch.no_grad()
    def after_update(self, model, optimizer, batch, token, *, gradient_norm, max_gradient_norm):
        started = time.perf_counter()
        probe, previous = token['probe'], token['outputs']
        out, capture = self._forward(model, batch, probe)
        allowed = batch['allowed'][probe]
        pure = masked_distribution(out['logits'], allowed)
        epsilon_mix = token['epsilon_mix']
        behavior = masked_distribution(out['logits'], allowed, *epsilon_mix) if any(epsilon_mix) else pure
        post = self._probe_stats(out, capture, batch, probe, pure, behavior, token['output_relu'])
        named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        deltas = [(name, p-token['parameters'][name]) for name, p in named]
        moment_dot, moment_square, delta_square = {}, {}, {}
        for name, delta in deltas:
            if name in token['first_moments']:
                group, momentum = _group(name), token['first_moments'][name]
                moment_dot[group] = moment_dot.get(group, 0.)+(delta*momentum).sum()
                moment_square[group] = moment_square.get(group, 0.)+momentum.square().sum()
                delta_square[group] = delta_square.get(group, 0.)+delta.square().sum()
        momentum_cosines = _numbers({group: value/(moment_square[group]*delta_square[group]).sqrt().clamp_min(1e-30)
            for group, value in moment_dot.items()})
        old_a, new_a = token['capture']['omega_pre'], capture['omega_pre']
        old_z, new_z = token['capture']['z_g'], capture['z_g']
        old_weight = token['parameters']['omega_head.0.weight']
        delta_weight = model.omega_head[0].weight-old_weight
        delta_bias = model.omega_head[0].bias-token['parameters']['omega_head.0.bias']
        input_part = F.linear(new_z-old_z, old_weight)
        weight_part = F.linear(old_z, delta_weight, delta_bias)
        interaction = F.linear(new_z-old_z, delta_weight)
        row = {**token['meta'], 'pre': token['pre'], 'post': post,
            'action_weight_gradient_l2_preclip': token['action_weight_gradient_l2_preclip'],
            'action_bias_gradient_preclip': token['action_bias_gradient_preclip'],
            'action_weight_delta_l2': (model.policy_head[2].weight -
                token['parameters']['policy_head.2.weight']).norm(dim=1).tolist(),
            'action_bias_delta': (model.policy_head[2].bias - token['parameters']['policy_head.2.bias']).tolist(),
            'gradient_preclip': token['gradient_preclip'],
            'gradient_total_preclip': float(gradient_norm),
            'gradient_clip_factor': min(1., max_gradient_norm/(gradient_norm+1e-6)),
            'parameter_delta': _named_norms(deltas),
            'delta_cosine_with_pre_adam_first_moment': momentum_cosines,
            'adam_pre': token['adam_pre'], 'adam_post': self._adam_stats(optimizer, named),
            'representation_shift': {key: _tensor_stats((out[key]-previous[key]).norm(dim=-1))
                for key in ('mu_s', 'sigma_s', 'mu_g', 'sigma_g', 'psi', 'omega')},
            'omega_preactivation_shift': dict(actual=_tensor_stats(new_a-old_a),
                encoder_input=_tensor_stats(input_part), omega_parameters=_tensor_stats(weight_part),
                interaction=_tensor_stats(interaction),
                **_numbers(dict(reconstruction_max_error=(new_a-old_a-input_part-weight_part-interaction).abs().max(),
                    active_to_inactive_fraction=((old_a > 0)&(new_a <= 0)).float().mean(),
                    inactive_to_active_fraction=((old_a <= 0)&(new_a > 0)).float().mean()))),
            'learning_rates': [float(group['lr']) for group in optimizer.param_groups]}
        summary = dict(omega=post['omega_all_closed_fraction'], policy=post['policy_all_closed_fraction'],
            gradient=float(gradient_norm), delta=row['parameter_delta']['groups'].get('total', 0.))
        summary.update(grad_rows=row['action_weight_gradient_l2_preclip'],
                       delta_rows=row['action_weight_delta_l2'])
        if 'probabilities' in token:
            post['policy_mean_probabilities'] = post['action_behavior_probabilities']
            old_p, old_logp = token['probabilities'].double(), token['log_probabilities'].double()
            terms = torch.where(old_p > 0, old_p*(old_logp-behavior.logits.double()), 0.)
            kl = terms.sum(-1).clamp_min(0.)
            row['fixed_probe_policy_kl'] = _numbers(dict(mean=kl.mean(), p99=torch.quantile(kl, .99), max=kl.max()))
            summary['kl'] = row['fixed_probe_policy_kl']['mean']
        self._write('update_diagnostics.jsonl', row)
        self._rows.append(summary)
        self._seconds += time.perf_counter()-started

    def finish_round(self):
        last = self._rows[-1] if self._rows else {}
        summary = dict(diagnostics_enabled=True, diagnostics_seconds=self._seconds,
            diagnostic_updates=len(self._rows), diagnostic_probe_limit=self.sample_limit,
            diagnostic_omega_all_closed_last=last.get('omega'),
            diagnostic_policy_all_closed_last=last.get('policy'),
            diagnostic_max_parameter_delta=max((row['delta'] for row in self._rows), default=0.))
        if 'kl' in last:
            summary['diagnostic_max_single_update_policy_kl'] = max(row['kl'] for row in self._rows)
        for source, key in [('grad_rows', 'action_weight_gradient_l2_preclip_mean'),
                            ('delta_rows', 'action_weight_delta_l2_mean')]:
            vectors = [r[source] for r in self._rows if r[source] is not None]
            summary[key] = [sum(col)/len(col) for col in zip(*vectors)] if vectors else None
        return summary
def fixed_value_probe(model, state, goal):
    """Use unchanged views and goal noise to track representation scale and d(mean V)/dθ."""
    with torch.enable_grad():
        generator = torch.Generator(device='cpu').manual_seed(351124)
        noise = torch.randn((len(state), model.feature_dim), generator=generator).to(state)
        out = model(state, goal, epsilon=noise)
        gradients = torch.autograd.grad(out['value'].mean(),
            [p for p in model.parameters() if p.requires_grad], allow_unused=True)
        return dict(views=len(state), mean_state_feature_norm=float(out['mu_s'].detach().norm(dim=1).mean()),
                    mean_successor_norm=float(out['psi'].detach().norm(dim=1).mean()),
                    mean_omega_norm=float(out['omega'].detach().norm(dim=1).mean()),
                    mean_value_parameter_gradient_norm=float(torch.stack([
                        g.detach().norm() for g in gradients if g is not None]).norm()))
