"""Train the existing policy head on certified sets of navigation actions."""
import torch


GROUPS = ('far_move', 'far_turn', 'near_turn', 'near_stop')


def route_logits(model, state, goal):
    """The ordinary five policy scores, with the route gradient stopped at the head input."""
    with torch.no_grad():
        state_mean, _ = model.encode(state)
        goal_mean, _ = model.encode(goal)
        scene, psi = model._scene_and_successor(state_mean, goal_mean)
        inputs = (model.policy_inputs(scene, psi) if hasattr(model,'policy_inputs')
                  else torch.cat((scene, psi), dim=-1))
    return model.policy_head(inputs)


def set_loss(logits, allowed, optimal):
    """Negative log of total probability on all certified optimal, permitted actions."""
    if allowed.dtype != torch.bool or optimal.dtype != torch.bool or allowed.shape != logits.shape or optimal.shape != logits.shape:
        raise ValueError('Expected boolean legal and optimal action masks matching policy scores')
    if not bool(optimal.any(-1).all()) or bool((optimal & ~allowed).any()):
        raise ValueError('Every route label must be a nonempty subset of the enabled actions')
    scores = logits.masked_fill(~allowed, -torch.inf)
    cost = scores.logsumexp(-1) - scores.masked_fill(~optimal, -torch.inf).logsumexp(-1)
    prediction = scores.detach().argmax(-1, keepdim=True)
    correct = optimal.gather(1, prediction).flatten()
    return cost.mean(), correct, (-cost.detach()).exp()


def summarize(group, correct, mass):
    def summary(hits, probabilities):
        n = len(hits)
        count = int(hits.sum())
        return dict(count=n, correct=count, top1_rate=count/n if n else None,
                    optimal_mass=float(probabilities.mean()) if n else None)

    result = summary(correct, mass)
    result['by_group'] = {name: summary(correct[group == i], mass[group == i])
                          for i, name in enumerate(GROUPS)}
    return result


@torch.no_grad()
def measure_routes(model, examples):
    """Evaluate the unmodified pure policy on immutable spatially held-out labels."""
    correct, mass = [], []
    for begin in range(0, len(examples), 128):
        part = slice(begin, begin + 128)
        logits = route_logits(model, examples.state[part], examples.goal[part])
        _, hits, probabilities = set_loss(logits, examples.allowed[part], examples.optimal[part])
        correct.append(hits)
        mass.append(probabilities)
    if not correct:
        raise ValueError('Held-out route set is empty')
    correct = torch.cat(correct).cpu()
    result = summarize(examples.group.cpu(), correct, torch.cat(mass).cpu())
    if hasattr(examples, 'pair_id'):
        pair_id = examples.pair_id.cpu()
        ids = torch.unique(pair_id[pair_id > 0])
        both = 0
        for key in ids:
            members = pair_id == key
            if int(members.sum()) != 2:
                raise ValueError('Each held-out route swap must contain two decisions')
            both += int(correct[members].all())
        result['swap_pairs'] = dict(count=len(ids), both_correct=both,
                                    both_correct_rate=both/len(ids) if len(ids) else None)
    return result


class RoundRouteLoss:
    """Consume labels once over all PPO passes, through the same optimizer as PPO."""
    def __init__(self, examples, batches_per_pass, passes, coefficient):
        self.examples = examples
        self.steps = batches_per_pass * passes
        self.round_weight = coefficient * batches_per_pass
        self.records = []
        self.loss_sum = 0.
        group = examples.group.detach().cpu()
        if group.shape != (len(examples),) or not bool(((group >= 0) & (group < len(GROUPS))).all()):
            raise ValueError('Unknown route supervision group')
        rows = [(group == i).nonzero().flatten() for i in range(len(GROUPS))]
        if any(len(r) == 0 for r in rows):
            raise ValueError('A balanced route batch needs move, turn and STOP examples')
        # Interleave the four kinds even when a round budget does not divide evenly.
        order = [int(r[j]) for j in range(max(map(len, rows))) for r in rows if j < len(r)]
        self.order = torch.tensor(order, dtype=torch.long, device=examples.group.device)

    def backward(self, model, update):
        n = len(self.order)
        start, stop = update*n//self.steps, (update+1)*n//self.steps
        if start == stop:
            return 0.
        idx = self.order[start:stop]
        e = self.examples
        logits = route_logits(model, e.state[idx], e.goal[idx])
        comparison=getattr(e,'comparison',None)
        legal=e.allowed[idx] if comparison is None else comparison[idx]
        loss, hits, mass = set_loss(logits, legal, e.optimal[idx])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite navigation route loss')
        weighted = loss * (self.round_weight * len(idx)/n)
        weighted.backward()
        self.loss_sum += float(loss.detach()) * len(idx)
        self.records.append((hits, mass))
        return float(weighted.detach())

    def metrics(self):
        hits = torch.cat([item[0] for item in self.records]).cpu()
        mass = torch.cat([item[1] for item in self.records]).cpu()
        if len(hits) != len(self.examples):
            raise RuntimeError('Route labels must be used exactly once per rollout')
        result = summarize(self.examples.group[self.order].cpu(), hits, mass)
        return dict(route_loss=self.loss_sum/len(hits), route_training=result)
