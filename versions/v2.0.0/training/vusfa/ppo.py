"""Synchronous PPO with joint VUSFA objectives and a goal-only dual constraint."""
import math
import torch
from .rollout import masked_distribution, model_fingerprint, behavior_forward, exploration_rates


def linear_learning_rate(initial, completed_environment_steps, total_environment_steps):
    """Count fresh environment steps once, independently of PPO data reuse."""
    if not math.isfinite(initial) or initial < 0:
        raise ValueError('Initial learning rate must be finite and nonnegative')
    if total_environment_steps <= 0 or completed_environment_steps < 0:
        raise ValueError('Environment budget must be positive; completed steps nonnegative')
    return initial * max(0., 1. - completed_environment_steps / total_environment_steps)


def validate_action_pair_config(config):
    count = config.get('action_pair_count_per_round', 0)
    weight = config.get('action_pair_loss_coefficient', 0.)
    if type(count) is not int or count < 0 or count % 2:
        raise ValueError('action_pair_count_per_round must be an even, nonnegative integer')
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0:
        raise ValueError('action_pair_loss_coefficient must be finite and nonnegative')
    if bool(count) != bool(weight):
        raise ValueError('Enable or disable the action pair budget and coefficient together')
    if count and config.get('policy_output_activation') != 'linear':
        raise ValueError('Paired direction supervision requires linear policy scores')
    direction_lr = config.get('direction_learning_rate', 0.)
    if type(direction_lr) not in (int, float) or not math.isfinite(direction_lr) or direction_lr < 0:
        raise ValueError('direction_learning_rate must be finite and nonnegative')
    if direction_lr and count:
        size = config.get('direction_batch_size')
        if type(size) is not int or size < 1:
            raise ValueError('direction_batch_size must be a positive integer')
        if config.get('direction_objective') not in (None, 'turn_stop_far_anchor'):
            raise ValueError('Unknown direction_objective')


class _RoundActionPairs:
    """Consume each independent pair once across all optimization passes of a rollout."""
    def __init__(self, pairs, batches_per_pass, passes, coefficient):
        self.pairs = pairs
        self.updates = batches_per_pass * passes
        self.round_weight = coefficient * batches_per_pass
        self.loss_sum = 0.
        self.far_correct = self.near_correct = self.far_count = self.near_count = 0

    def backward(self, model, update):
        from .action_pairs import action_pair_loss

        count = len(self.pairs)
        start = update * count // self.updates
        stop = (update + 1) * count // self.updates
        if start == stop:
            return 0.
        loss, stats = action_pair_loss(model, self.pairs, start, stop)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Non-finite paired action loss')
        # The sum of these coefficients over all updates equals round_weight
        # regardless of the number of PPO passes or the size of the last slice.
        weighted = loss * (self.round_weight * (stop - start) / count)
        weighted.backward()
        self.loss_sum += float(loss.detach()) * (stop - start)
        self.far_correct += stats['far_correct_pairs']
        self.near_correct += stats['near_correct_pairs']
        self.far_count += stats['far_pairs']
        self.near_count += stats['near_pairs']
        return float(weighted.detach())

    def metrics(self):
        if self.far_count + self.near_count != len(self.pairs):
            raise AssertionError('Paired samples must cover the round budget once')
        return dict(action_pair_count=len(self.pairs), action_pair_loss=self.loss_sum / len(self.pairs),
                    action_pair_far_count=self.far_count, action_pair_near_count=self.near_count,
                    action_pair_far_correct_rate=self.far_correct / self.far_count,
                    action_pair_near_correct_rate=self.near_correct / self.near_count if self.near_count else None)


class _DirectionUpdate:
    """Independent Adam moments for exactly the left/right weight and bias rows."""
    def __init__(self, model, learning_rate, batch_size):
        self.head = model.policy_head[2]
        self.parameters = [torch.nn.Parameter(p[2:4].detach().clone())
                           for p in (self.head.weight, self.head.bias)]
        self.optimizer = torch.optim.Adam(self.parameters, lr=learning_rate, eps=1e-5)
        self.batch_size = batch_size
        self.steps = 0

    def update(self, model, pairs):
        from .action_pairs import action_pair_loss

        head_params = (self.head.weight, self.head.bias)
        with torch.no_grad():
            for parameter, source in zip(self.parameters, head_params):
                parameter.copy_(source[2:4])  # Start at the post-PPO readout.

        loss_sum = correct = updates = 0
        for start in range(0, len(pairs), self.batch_size):
            stop = min(start + self.batch_size, len(pairs))
            loss, stats = action_pair_loss(model, pairs, start, stop)
            grads = torch.autograd.grad(loss, head_params)
            if not torch.isfinite(loss) or any(not torch.isfinite(g).all() for g in grads):
                raise FloatingPointError('Non-finite independent direction loss or gradient')
            for parameter, grad in zip(self.parameters, grads):
                parameter.grad = grad[2:4].contiguous()
            self.optimizer.step()
            with torch.no_grad():
                for target, parameter in zip(head_params, self.parameters):
                    if not torch.isfinite(parameter).all():
                        raise FloatingPointError('Non-finite direction readout')
                    target[2:4].copy_(parameter)
            correct += stats['near_correct_pairs']
            loss_sum += float(loss.detach()) * (stop - start)
            self.steps += 1
            updates += 1
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            after = 0
            for start in range(0, len(pairs), self.batch_size):
                _, stats = action_pair_loss(model, pairs, start, min(start + self.batch_size, len(pairs)))
                after += stats['near_correct_pairs']
        return dict(direction_loss=loss_sum / len(pairs), action_pair_near_count=len(pairs),
                    action_pair_near_correct_rate=correct / len(pairs),
                    direction_near_correct_rate_after=after / len(pairs),
                    direction_learning_rate=self.optimizer.param_groups[0]['lr'],
                    direction_optimizer_steps=updates, total_direction_optimizer_steps=self.steps)


def joint_loss_terms(out, batch, indices, advantages, config, beta):
    """Sample means; scalar V error and full-vector SF/KL, without latent averaging."""
    distribution = masked_distribution(out['logits'], batch['allowed'][indices],
                                       *exploration_rates(config))
    log_ratio = distribution.log_prob(batch['actions'][indices]) - batch['old_logp'][indices]
    ratio = log_ratio.exp()
    surrogate = torch.minimum(ratio * advantages[indices],
        ratio.clamp(1-config['clip_epsilon'], 1+config['clip_epsilon']) * advantages[indices])
    policy = -surrogate.mean()
    value = (out['value'] - batch['returns'][indices]).square().mean()
    successor = (out.get('sf_prediction', out['psi']) - batch['sf_returns'][indices]).square().sum(-1).mean()
    entropy = distribution.entropy().mean()
    goal_kl = out['kl'].mean()
    bottleneck = goal_kl - config['information_capacity']
    weighted_value = config['value_coefficient'] * value
    weighted_successor = config['successor_coefficient'] * successor
    weighted_bottleneck = beta * bottleneck
    loss = policy + weighted_value + weighted_successor - config['entropy_coefficient']*entropy + weighted_bottleneck
    return loss, dict(policy_loss=policy, value_loss=value, successor_loss=successor,
        entropy=entropy, kl_loss=goal_kl, bottleneck=bottleneck,
        weighted_value_loss=weighted_value, weighted_successor_loss=weighted_successor,
        weighted_bottleneck_loss=weighted_bottleneck, total_loss=loss,
        approximate_kl=((ratio-1)-log_ratio).mean(),
        clip_fraction=((ratio-1).abs() > config['clip_epsilon']).float().mean())


class PPO:
    objective_version = 2

    def __init__(self, model, config, *, total_environment_steps):
        linear_learning_rate(config['learning_rate'], 0, total_environment_steps)
        if type(total_environment_steps) is not int:
            raise ValueError('Environment budget must be an integer')
        self.model, self.config = model, dict(config)
        validate_action_pair_config(config)
        if (config.get('policy_output_activation', 'relu') == 'linear'
                or any(exploration_rates(config))):
            self.objective_version = 3
        if config.get('action_pair_count_per_round', 0):
            self.objective_version = 4
        self.direction = None
        if config.get('direction_learning_rate', 0) and config.get('action_pair_count_per_round', 0):
            if config.get('direction_objective') == 'turn_stop_far_anchor':
                from .direction_training import TurnStopUpdate
                self.objective_version = 6
                self.direction = TurnStopUpdate(model, config['direction_learning_rate'],
                                                 config['direction_batch_size'], config['seed'])
            else:
                self.objective_version = 5
                self.direction = _DirectionUpdate(model, config['direction_learning_rate'],
                                                   config['direction_batch_size'])
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], eps=1e-5)
        self.beta = 0.0
        self.total_environment_steps = total_environment_steps
        self.completed_environment_steps = self.optimizer_steps = self.dual_updates = 0
        self.diagnostics = None  # Optional observer; never part of the objective/checkpoint.

    def state_dict(self):
        state = dict(objective_version=self.objective_version, optimizer=self.optimizer.state_dict(),
            beta=self.beta, completed_environment_steps=self.completed_environment_steps,
            total_environment_steps=self.total_environment_steps,
            optimizer_steps=self.optimizer_steps, dual_updates=self.dual_updates)
        if self.direction is not None:
            state.update(direction_optimizer=self.direction.optimizer.state_dict(),
                         direction_optimizer_steps=self.direction.steps)
        return state

    def load_state_dict(self, state):
        if state['objective_version'] != self.objective_version:
            raise ValueError('Incompatible objective version')
        if state['total_environment_steps'] != self.total_environment_steps:
            raise ValueError('Checkpoint environment budget differs from configured budget')
        for key in ('completed_environment_steps', 'optimizer_steps', 'dual_updates'):
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(f'Invalid checkpoint counter: {key}')
        if state['optimizer_steps'] != state['dual_updates']:
            raise ValueError('Each optimizer step must have exactly one dual update')
        if not math.isfinite(state['beta']) or state['beta'] < 0:
            raise ValueError('Invalid checkpoint beta')
        self.optimizer.load_state_dict(state['optimizer'])
        if self.direction is not None:
            count = state['direction_optimizer_steps']
            if type(count) is not int or count < 0:
                raise ValueError('Invalid checkpoint independent direction step counter')
            self.direction.optimizer.load_state_dict(state['direction_optimizer'])
            expected = 2 if count else 0  # weight rows and bias rows
            if (len(self.direction.optimizer.state) != expected or
                    any(float(s['step']) != count for s in self.direction.optimizer.state.values())):
                raise ValueError('Checkpoint direction Adam moments and counter disagree')
            self.direction.steps = count
        for key in ('beta', 'completed_environment_steps', 'optimizer_steps', 'dual_updates'):
            setattr(self, key, state[key])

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
        if self.direction is not None:
            from .action_pairs import StageActionPairs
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
                _, log_probs, _ = behavior_forward(model, batch['state'][idx], batch['goal'][idx],
                                                   batch['epsilon'][idx], batch['allowed'][idx],
                                                   *exploration_rates(cfg))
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
                        current_kl += float(model.goal_kl(batch['goal'][idx]).sum()) / len(indices)
                if not math.isfinite(current_kl):
                    raise FloatingPointError('Non-finite current goal KL')
                beta_candidate = max(0., self.beta + cfg['dual_learning_rate'] *
                                     (current_kl - cfg['information_capacity']))
                if not math.isfinite(beta_candidate):
                    raise FloatingPointError('Non-finite beta')
                diagnostic_token = None
                if diagnostics is not None:
                    diagnostic_token = diagnostics.before_update(model, self.optimizer, batch, indices, adv,
                        cfg, beta_candidate, epoch=epoch+1, minibatch=begin//cfg['minibatch_size']+1,
                        update_index=updates+1, global_optimizer_step=self.optimizer_steps+1,
                        loss_function=joint_loss_terms)
                self.optimizer.zero_grad(set_to_none=True)
                for offset in range(0, len(indices), cfg['microbatch_size']):
                    idx = indices[offset:offset+cfg['microbatch_size']]
                    out = model(batch['state'][idx], batch['goal'][idx], epsilon=batch['epsilon'][idx])
                    loss, values = joint_loss_terms(out, batch, idx, adv, cfg, beta_candidate)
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
        post_update_goal_kl = 0.
        with torch.no_grad():
            for begin in range(0, size, cfg['microbatch_size']):
                idx = slice(begin, begin+cfg['microbatch_size'])
                post_update_goal_kl += float(model.goal_kl(batch['goal'][idx]).sum())/size
        if not math.isfinite(post_update_goal_kl):
            raise FloatingPointError('Non-finite post-update goal KL')
        self.completed_environment_steps += size
        diagnostic_metrics = diagnostics.finish_round() if diagnostics is not None else {}
        return {**{key: val / seen for key, val in totals.items()}, **diagnostic_metrics,
                **pair_metrics,
                'optimizer_steps': updates, 'total_optimizer_steps': self.optimizer_steps,
                'dual_updates': updates, 'total_dual_updates': self.dual_updates,
                'gradient_clips': clipped, 'max_gradient_norm': max_norm,
                'beta': self.beta, 'beta_start': beta_start,
                'current_goal_kl_before_updates': current_kl_sum / seen,
                'post_update_goal_kl_nats': post_update_goal_kl,
                'learning_rate': learning_rate,
                'next_learning_rate': linear_learning_rate(cfg['learning_rate'],
                    self.completed_environment_steps, self.total_environment_steps),
                'sample_reuse_min': int(coverage.min()), 'sample_reuse_max': int(coverage.max()),
                'initial_logp_max_error': initial_logp_error,
                'consistency_retries': consistency_retries}
