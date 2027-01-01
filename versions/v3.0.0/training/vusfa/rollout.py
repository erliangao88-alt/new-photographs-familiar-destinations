"""On-policy collection with targets fixed for the subsequent PPO update."""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import torch
from .sf_teacher import SFTargetTeacher
from .rollout_diagnostics import (EPISODE_DIAGNOSTIC_WIDTH, transition_diagnostics,
    accumulate_episode_diagnostics, episode_diagnostic_record, summarize_diagnostics)


def exploration_rates(config):
    """Return mutually exclusive legacy turn and STOP-preserving movement mixture rates."""
    return config.get('turn_exploration_epsilon', 0.), config.get('non_stop_exploration_epsilon', 0.)


def masked_distribution(logits, allowed, turn_exploration_epsilon=0.0, non_stop_exploration_epsilon=0.0):
    """Categorical over legal actions, optionally redistributing a portion of movement mass."""
    if not bool(allowed.any(-1).all()):
        raise ValueError("Every state must allow at least one action")
    if isinstance(turn_exploration_epsilon, bool) or not 0 <= turn_exploration_epsilon <= 1:
        raise ValueError("turn_exploration_epsilon must be between 0 and 1")
    if type(non_stop_exploration_epsilon) not in (int, float) or not 0 <= non_stop_exploration_epsilon <= 1:
        raise ValueError("non_stop_exploration_epsilon must be between 0 and 1")
    if non_stop_exploration_epsilon:
        if turn_exploration_epsilon or logits.size(-1) != 5:
            raise ValueError("Non-STOP mixing requires five actions and no legacy turn mixture")
        # Average unnormalized weights of legal non-STOP actions. Their total is
        # conserved, so the probability of STOP is the same as under the pure policy.
        # A finite dummy row keeps logsumexp's gradient defined for STOP-only masks.
        movement = allowed[..., :4]
        count = movement.sum(-1, keepdim=True)
        scores = logits - logits.masked_fill(~allowed, -torch.inf).amax(-1, keepdim=True).detach()
        legal_moves = scores[..., :4].masked_fill(~movement, -torch.inf)
        legal_moves = torch.where(count > 0, legal_moves, 0.)
        log_average = torch.logsumexp(legal_moves, dim=-1, keepdim=True) - count.clamp_min(1).to(logits.dtype).log()
        epsilon = non_stop_exploration_epsilon
        if epsilon == 1:
            mixed = log_average.expand_as(legal_moves)
        else:
            mixed = torch.logaddexp(legal_moves + math.log1p(-epsilon), log_average + math.log(epsilon))
        scores = torch.cat((mixed, scores[..., 4:]), dim=-1)
        return torch.distributions.Categorical(logits=scores.masked_fill(~allowed, -torch.inf))
    if turn_exploration_epsilon == 0:
        return torch.distributions.Categorical(logits=logits.masked_fill(~allowed, -float('inf')))
    if logits.size(-1) != 5:
        raise ValueError("Turn exploration requires forward, backward, left, right and STOP")
    # Work in log space so a rare legal action retains its correct log probability.
    # Unnormalized turn weights can be mixed before the shared softmax because
    # their sum is unchanged. Single-legal-turn and no-turn rows stay untouched.
    logits = logits - logits.masked_fill(~allowed, -float('inf')).amax(-1, keepdim=True).detach()
    both_allowed = allowed[..., 2:4].all(-1, keepdim=True)
    turn_logits = torch.where(both_allowed, logits[..., 2:4], 0.)
    uniform = torch.logsumexp(turn_logits, dim=-1, keepdim=True) + math.log(turn_exploration_epsilon / 2)
    if turn_exploration_epsilon == 1:
        mixed = uniform.expand_as(turn_logits)
    else:
        mixed = torch.logaddexp(turn_logits + math.log1p(-turn_exploration_epsilon), uniform)
    turns = torch.where(both_allowed, mixed, logits[..., 2:4])
    scores = torch.cat((logits[..., :2], turns, logits[..., 4:]), dim=-1)
    return torch.distributions.Categorical(logits=scores.masked_fill(~allowed, -float('inf')))


def model_fingerprint(model):
    """Detect any parameter/buffer mutation across synchronous collection."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def behavior_forward(model, state, goal, epsilon, allowed, turn_exploration_epsilon=0.0, non_stop_exploration_epsilon=0.0):
    """Identical FP32 input layout and normalization for collection and checking.

    Preserve the original chunk boundaries when replaying this call. Numerical
    checking does not resample epsilon or change the optimization objective.
    """
    with torch.autocast(device_type=state.device.type, enabled=False):
        out = model(state.contiguous(), goal.contiguous(), epsilon=epsilon.contiguous())
        distribution = masked_distribution(out['logits'], allowed.contiguous(), turn_exploration_epsilon,
                                           non_stop_exploration_epsilon)
    return out, distribution.logits, distribution.probs


@torch.no_grad()
def n_step_targets(rewards, next_phi, next_values, next_psi, terminated, truncated, gamma):
    """T x N targets, cutting resets and bootstrapping time limits at their FINAL obs.

    STOP is terminal (zero tail). A time limit cuts the recursion but bootstraps
    the final observation, never the next episode. The last rollout step also
    bootstraps. SF uses next-state means, as in the upstream training_thread.
    """
    values = torch.empty_like(rewards)
    successor = torch.empty_like(next_phi)
    carry_v, carry_sf = next_values[-1], next_psi[-1]
    for t in reversed(range(len(rewards))):
        boundary = terminated[t] | truncated[t]
        tail_v = torch.where(boundary, next_values[t], carry_v)
        tail_sf = torch.where(boundary[:, None], next_psi[t], carry_sf)
        alive = (~terminated[t]).to(rewards.dtype)
        carry_v = rewards[t] + gamma * alive * tail_v
        carry_sf = next_phi[t] + gamma * alive[:, None] * tail_sf
        values[t], successor[t] = carry_v, carry_sf
    return values, successor


class FrozenFeatureCache:
    """Immutable visual features; evicted native images do not invalidate saved features."""
    def __init__(self, room, vision, batch_size=32, capacity=8192):
        self.room, self.vision = room, vision
        self.batch_size, self.capacity = batch_size, capacity
        self.cache = OrderedDict()

    @torch.no_grad()
    def get(self, indices):
        shape = indices.shape
        keys = indices.detach().cpu().reshape(-1).tolist()
        unique = list(dict.fromkeys(keys))
        missing = [k for k in unique if k not in self.cache]
        # Do not evict while constructing one request: a request may exceed capacity.
        for offset in range(0, len(missing), self.batch_size):
            part = missing[offset:offset + self.batch_size]
            ids = torch.tensor(part, device=self.room.device, dtype=torch.long)
            features = self.vision(self.room.rgb[ids])
            for key, feature in zip(part, features):
                self.cache[key] = feature.detach().clone()
        output = torch.stack([self.cache[key] for key in keys]).reshape(*shape, 2048)
        for key in unique:
            self.cache.move_to_end(key)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return output


@dataclass
class Rollout:
    tensors: dict
    metrics: dict
    episodes: list
    policy_fingerprint: str | None = None


def navigation_progress(data, episodes):
    strata = {f'{distance}_{heading}': dict(completed=0, successes=0)
              for distance in ('near', 'far') for heading in ('aligned', 'misaligned')}
    corrected = dict(completed=0, successes=0)
    for episode in episodes:
        distance, heading = episode['start_distance_m'], episode['start_heading_error_deg']
        if distance is None or heading is None:
            continue
        name = ('near_' if distance <= 1. else 'far_') + ('aligned' if heading <= 25. else 'misaligned')
        strata[name]['completed'] += 1
        strata[name]['successes'] += int(episode['success'])
        if episode.get('near_correcting_turns', 0) > 0:
            corrected['completed'] += 1
            corrected['successes'] += int(episode['success'])
    far = data['distance_before'] > 1.
    stopped = data['actions'].detach().cpu() == 4
    first = far & (data['episode_step_before'] == 0)
    first_four = far & (data['episode_step_before'] < 4)
    return dict(start_pose_outcomes=strata, near_correction_outcomes=corrected,
                far_first_step_opportunities=int(first.sum()), far_first_step_stops=int((first & stopped).sum()),
                far_early_step_opportunities=int(first_four.sum()), far_early_step_stops=int((first_four & stopped).sum()))


class Collector:
    def __init__(self, room, model, vision, config, *, sf_teacher=None):
        self.room, self.model, self.config = room, model, config
        self.sf_teacher = sf_teacher
        if sf_teacher is None and config.get('sf_target_tau') is not None:
            self.sf_teacher = SFTargetTeacher(model, config['sf_target_tau'])
        self.features = FrozenFeatureCache(room, vision, config['vision_batch_size'],
                                          config['feature_cache_size'])
        self.episode_returns = torch.zeros(room.lanes, device=room.device)
        self.episode_start_values = torch.zeros_like(self.episode_returns)
        self.goal_curriculum = None
        if config.get('goal_curriculum') is not None:
            from .goal_curriculum import GoalCurriculum
            self.goal_curriculum = GoalCurriculum(config['goal_curriculum'])
            room.set_active_goals(self.goal_curriculum.active_goal_indices)
        self.record_diagnostics = config.get('record_diagnostics', False)
        if type(self.record_diagnostics) is not bool:
            raise ValueError('record_diagnostics must be boolean')
        if self.record_diagnostics:
            self.episode_diagnostics = torch.zeros((room.lanes, EPISODE_DIAGNOSTIC_WIDTH),
                                                   dtype=torch.float64, device='cpu')
        self.round_number = 0
        room.reset(render=False)

    @torch.no_grad()
    def collect(self):
        room, model, cfg = self.room, self.model, self.config
        fingerprint = model_fingerprint(model)
        self.round_number += 1
        model.eval()
        room.begin_wave()
        records, episodes = [], []
        chunk_size = cfg.get('policy_forward_batch_size', cfg.get('microbatch_size', 512))
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError('policy_forward_batch_size must be a positive integer')
        chunks_per_step = (room.lanes + chunk_size - 1) // chunk_size
        for step in range(cfg['rollout_steps']):
            if self.record_diagnostics:
                history_before = room.history_pose_indices.detach().cpu().clone()
                steps_before = room.steps.detach().cpu().clone()
            state = self.features.get(room.history_pose_indices)
            goal_ids = room.goal_pose_indices[room.goal_indices]
            goal = self.features.get(goal_ids)[:, None, :].expand(-1, cfg['history_frames'], -1)
            epsilon = torch.randn((room.lanes, 512), device=room.device)
            allowed = room.allowed.clone()
            outputs, log_probs, probabilities = [], [], []
            for begin in range(0, room.lanes, chunk_size):
                sl = slice(begin, begin + chunk_size)
                part, logp, probs = behavior_forward(model, state[sl], goal[sl], epsilon[sl], allowed[sl],
                                                     *exploration_rates(cfg))
                outputs.append(part)
                log_probs.append(logp)
                probabilities.append(probs)
            out = {key: torch.cat([part[key] for part in outputs])
                   for key in outputs[0] if outputs[0][key].ndim > 0}
            log_probs, probabilities = torch.cat(log_probs), torch.cat(probabilities)
            actions = torch.multinomial(probabilities, num_samples=1, replacement=True).squeeze(-1)
            self.episode_start_values = torch.where(room.steps == 0, out['value'],
                                                   self.episode_start_values)
            goals_before = room.goal_indices.clone()
            rewards, terminated, truncated, hit = room.step(actions)
            # Capture final observation BEFORE any reset. Goals still belong to this episode.
            next_state = self.features.get(room.history_pose_indices)
            # Preserve the rollback version's SAME epsilon for the successor
            # state. Only the call shape/layout changes for numerical stability.
            next_values, next_phis, next_successors = [], [], []
            for begin in range(0, room.lanes, chunk_size):
                sl = slice(begin, begin + chunk_size)
                final_state = next_state[sl].contiguous()
                old_goal = goal[sl].contiguous()
                online_next = model(final_state, old_goal, epsilon=epsilon[sl].contiguous())
                next_values.append(online_next['value'])
                if self.sf_teacher is None:
                    phi, successor = online_next['mu_s'], online_next['psi']
                    if cfg.get('sf_scale_mode') == 'bounded_v1':
                        phi = model.immediate_features(phi)
                else:
                    phi, successor = self.sf_teacher(final_state, old_goal)
                next_phis.append(phi)
                next_successors.append(successor)
            next_value = torch.cat(next_values)
            records.append(dict(state=state, goal=goal, epsilon=epsilon, allowed=allowed,
                                actions=actions, old_logp=log_probs.gather(1, actions[:, None]).squeeze(1),
                                behavior_chunk=torch.arange(room.lanes, device=room.device)//chunk_size
                                               + step*chunks_per_step,
                                old_value=out['value'], rewards=rewards,
                                next_phi=torch.cat(next_phis), next_value=next_value,
                                next_psi=torch.cat(next_successors), terminated=terminated,
                                truncated=truncated, hit=hit, old_kl=out['kl']))
            if self.record_diagnostics:
                diagnostic = transition_diagnostics(room, history_before, room.history_pose_indices,
                    goals_before, goal_ids, steps_before, actions, rewards, hit)
                records[-1].update(diagnostic)
                records[-1].update(old_policy_probs=probabilities.detach().clone(),
                    old_policy_log_probs=log_probs.detach().clone(),
                    old_pure_policy_probs=masked_distribution(out['logits'], allowed).probs,
                    next_state=next_state.detach().to(device='cpu', copy=True),
                    success=room.last_success.detach().clone())
                accumulate_episode_diagnostics(self.episode_diagnostics, diagnostic,
                    actions, rewards, hit, cfg['gamma'])
            self.episode_returns += rewards
            ended = terminated | truncated
            for lane in ended.nonzero().flatten().tolist():
                episodes.append(dict(round=self.round_number, lane=lane,
                    goal_index=int(goals_before[lane]), length=int(room.steps[lane]),
                    episode_return=float(self.episode_returns[lane]),
                    start_value=float(self.episode_start_values[lane]),
                    success=bool(room.last_success[lane]), timeout=bool(truncated[lane]),
                    terminal_reward=float(rewards[lane])))
                if self.record_diagnostics:
                    episodes[-1].update(episode_diagnostic_record(self.episode_diagnostics, lane,
                        diagnostic, self.episode_start_values[lane], terminated[lane], next_value[lane]))
            if bool(ended.any()):
                self.episode_returns[ended] = 0
                if self.record_diagnostics:
                    self.episode_diagnostics[ended.detach().cpu()] = 0.
                room.reset(ended.nonzero().flatten(), render=False)
        data = {key: torch.stack([r[key] for r in records]) for key in records[0]}
        returns, sf_returns = n_step_targets(data['rewards'], data['next_phi'],
            data['next_value'], data['next_psi'], data['terminated'], data['truncated'], cfg['gamma'])
        data['returns'], data['sf_returns'] = returns, sf_returns
        data['advantages'] = returns - data['old_value']
        counts = torch.bincount(data['actions'].reshape(-1), minlength=5)
        metrics = dict(samples=int(data['actions'].numel()),
                       mean_reward=float(data['rewards'].mean()),
                       successes=sum(ep['success'] for ep in episodes),
                       completed_episodes=len(episodes),
                       action_counts=counts.cpu().tolist(),
                       blocked_moves=int(data['hit'].sum()),
                       mean_value=float(data['old_value'].mean()),
                       mean_return_target=float(returns.mean()),
                       value_target_mae=float((returns-data['old_value']).abs().mean()),
                       mean_goal_kl_nats=float(data['old_kl'].mean()),
                       mean_goal_kl_per_dim=float(data['old_kl'].mean()) / 512,
                       timeouts=int(data['truncated'].sum()))
        if self.record_diagnostics:
            metrics.update(summarize_diagnostics(data, episodes, len(room.goal_pose_indices)))
            if cfg.get('reward_version') == 'fixed_goal_potential_v1':
                metrics.update(navigation_progress(data, episodes))
            if self.goal_curriculum is not None:
                # Use the state before each action, including translations and STOP.
                near_misaligned = (data['distance_before'] <= 1.) & (data['heading_before'] > 25.)
                opportunities = int(near_misaligned.sum())
                stops = int((near_misaligned & (data['actions'].detach().cpu() == 4)).sum())
                metrics.update(near_misaligned_steps=opportunities, near_misaligned_stops=stops,
                               near_misaligned_stop_rate=stops / opportunities if opportunities else None)
            metrics['rollout_pure_action_probs'] = data['old_pure_policy_probs'].mean((0, 1)).tolist()
            metrics['rollout_behavior_action_probs'] = data['old_policy_probs'].mean((0, 1)).tolist()
        flat = {k: v.flatten(0, 1).detach().clone() for k, v in data.items()}
        if model_fingerprint(model) != fingerprint:
            raise RuntimeError('Model fingerprint changed during synchronous collection')
        return Rollout(flat, metrics, episodes, fingerprint)
