"""Certify first actions using native anchor paths and optimistic bounds on missing edges."""
from dataclasses import dataclass
import hashlib
from heapq import heapify, heappop, heappush

import numpy as np
import torch

from vusfa.direction_monitor import _anchor_pairs
from vusfa.env.fine_env import N_HEADINGS, STEP
from .route_loss import GROUPS

INF = 10000


def turns(a, b):
    d = (a - b) % N_HEADINGS
    return np.minimum(d, N_HEADINGS - d)


def _relaxed_cost(xz, heading, goal_xz, goal_heading):
    """Lower bound after a missing native move, allowing obstacle-free continuous travel.

    For k turns, translations can only lie on headings reachable along a walk
    from the current heading through the translation heading to a legal terminal
    heading. Project every possible trajectory onto 12 axes. Ignoring visit order,
    obstacles and integer combinations only enlarges the reachable region.
    """
    bins = np.arange(N_HEADINGS)
    vectors = np.stack((np.sin(bins*np.pi/12), np.cos(bins*np.pi/12)), axis=1)
    axes = vectors[:12]
    projections = np.abs(vectors @ axes.T)
    # Walking distance is at least straight-line distance. Allow native pose
    # tolerance (including the first unknown move) and additional numeric slack.
    delta = np.maximum(np.abs((np.asarray(goal_xz) - xz) @ axes.T) - 1.005, 0.)
    finish = np.maximum(0, turns(bins, goal_heading) - 1)
    needed = turns(heading, bins) + finish
    cost = np.full(len(xz), INF, np.int64)
    # With all 24 headings available the translation bound no longer improves;
    # extra turns past this point can only increase the relaxed cost.
    for k in range(int(needed.min()), int(needed.max()) + 1):
        # A move is +/- 0.25 m; the native checker permits 1 mm error per axis.
        advance = .25 * projections[needed <= k].max(axis=0) + .0015
        translations = np.ceil((delta/advance).max(axis=1) - 1.e-8).astype(np.int64)
        cost = np.minimum(cost, 1 + k + translations)
    return cost


def _distances(reverse, seeds):
    cost = np.asarray(seeds).copy()
    queue = [(int(cost[n]), n) for n in np.flatnonzero(cost < INF)]
    heapify(queue)
    while queue:
        c, n = heappop(queue)
        if c != cost[n]:
            continue
        for parent in reverse[n]:
            if c+1 < cost[parent]:
                cost[parent] = c+1
                heappush(queue, (c+1, parent))
    return cost


def certified_catalog(room):
    """Return exact winning first-action sets on certified base pose/goal rows.

    Every upper bound is witnessed by turns and verified cardinal native moves.
    Unknown noncardinal edges are legal competitors with optimistic continuation
    costs, never silently removed or marked blocked. Reject unresolved ties.
    """
    n = room._n_base*N_HEADINGS
    ids = np.arange(n)
    headings = ids % N_HEADINGS
    cells = ids // N_HEADINGS
    card = headings % 6 == 0
    nxt = np.full((n, 4), -1, np.int64)
    old = room._legacy_moves[cells[card]*4 + headings[card]//6, :2]
    nxt[card, :2] = old//4*24 + old%4*6
    nxt[:, 2] = cells*24 + (headings - 1) % 24
    nxt[:, 3] = cells*24 + (headings + 1) % 24
    reverse = [[] for _ in range(n)]
    for node, successors in enumerate(nxt):
        for successor in successors:
            if successor >= 0 and node != successor:
                reverse[successor].append(node)
    xyz = np.asarray(room._anchors[:, (0,2)], dtype=np.float64)
    goal_nodes = room.goal_pose_indices.tolist()
    labels = np.zeros((n,len(goal_nodes)), dtype=np.uint8)
    groups = np.full((n,len(goal_nodes)), -1, dtype=np.int8)
    costs = np.full((n,len(goal_nodes)), INF, np.int32)
    for g, goal in enumerate(goal_nodes):
        meters = np.array([room._base_distances[c,g] for c in range(room._n_base)])
        near = meters[cells] <= 1.
        terminal = near & (turns(headings,goal % 24) <= 1)
        terminal_cost = np.where(terminal,1,INF)
        upper = _distances(reverse,terminal_cost)
        unknown = np.full((n,2),INF,dtype=np.int64)
        for h in range(24):
            if h % 6 == 0:
                continue
            at = np.flatnonzero(headings == h)
            vec = STEP*np.array([np.sin(h*np.pi/12), np.cos(h*np.pi/12)])
            for a, offset in enumerate((vec,-vec)):
                unknown[at,a] = 1+_relaxed_cost(xyz[at]+offset,h,xyz[goal],goal%24)
        # A blocked action costs a step and returns to the original pose. It
        # cannot improve the first successful arrival and need not seed a bound.
        lower = _distances(reverse, np.minimum(terminal_cost,unknown.min(axis=1)))
        uq = np.full((n,5),INF,dtype=np.int64)
        lq = uq.copy()
        uq[:,4] = lq[:,4] = terminal_cost
        for a in range(4):
            known = nxt[:,a] >= 0
            uq[known,a] = np.minimum(INF,1+upper[nxt[known,a]])
            lq[known,a] = np.minimum(INF,1+lower[nxt[known,a]])
            if a < 2:
                lq[~known,a] = np.minimum(unknown[~known,a],1+lower[~known])
        shortest = uq.min(axis=1)
        win = uq == shortest[:,None]
        no_better_alternative = np.all(win | (lq > shortest[:,None]),axis=1)
        exact_tie = (win.sum(axis=1)==1) | (lq.min(axis=1) >= shortest)
        good = (shortest <= room.max_steps) & no_better_alternative & exact_tie
        code = (win.astype(np.uint8) @ (1<<np.arange(5))).astype(np.uint8)
        labels[good,g] = code[good]
        costs[good,g] = shortest[good]
        groups[good & ~near & ((code & 28)==0),g] = 0
        groups[good & ~near & ((code & 19)==0),g] = 1
        groups[good & near & ((code & 19)==0),g] = 2
        groups[good & near & (code == 16),g] = 3
    return labels,groups,costs

@dataclass
class RouteBatch:
    state: torch.Tensor
    goal: torch.Tensor
    allowed: torch.Tensor
    optimal: torch.Tensor
    group: torch.Tensor
    goal_index: torch.Tensor
    provenance: dict
    pair_id: torch.Tensor
    comparison: torch.Tensor | None = None

    def __len__(self):
        return len(self.state)


class RouteSampler:
    """Balanced certified examples plus labelled visits from the current rollout."""
    @torch.no_grad()
    def __init__(self, room, vision, cfg):
        self.seed, self.limit = cfg['seed'], room.max_steps
        self.dynamic = None
        self.dynamic_queries = cfg.get('dynamic_route_queries_per_round',5)
        self.dynamic_slots = cfg.get('dynamic_route_slots_per_round',64)
        if cfg.get('dynamic_route_enabled',False):
            from .route_dynamic import NativeWitnessPlanner
            self.dynamic = NativeWitnessPlanner(room)
        self.goals = np.asarray(room.goal_pose_indices.tolist(), np.int64)
        self.labels, self.groups, self.costs = certified_catalog(room)
        cells = np.arange(len(self.labels))//24
        held = {case['left_node']//24 for case in _anchor_pairs(room)}
        # Extend the established spatial holdout only where it lacks examples
        # of a task/goal. All four history entries respect the split.
        for g in range(len(self.goals)):
            for kind in range(len(GROUPS)):
                nodes = np.flatnonzero(self.groups[:,g] == kind)
                observed = cells[nodes]
                while np.isin(observed,list(held)).sum() < min(4,len(nodes)//3):
                    counts = np.bincount(observed[~np.isin(observed,list(held))])
                    if not len(counts):
                        break
                    held.add(int(counts.argmax()))
        self.held = np.array(sorted(held))
        self.train_mask = ~np.isin(cells, self.held)
        self.pool = {}
        hold_rows = []
        rng = np.random.default_rng(97013)
        catalog_digest = hashlib.sha256()
        for array in (self.labels, self.groups, self.costs, self.held):
            catalog_digest.update(np.ascontiguousarray(array).tobytes())
        for kind in range(len(GROUPS)):
            for g in range(len(self.goals)):
                nodes = np.flatnonzero(self.groups[:,g] == kind)
                self.pool[kind,g] = nodes[self.train_mask[nodes]]
                check = nodes[~self.train_mask[nodes]]
                if not len(check) or not len(self.pool[kind,g]):
                    raise ValueError(f'No spatially separated certificates for {GROUPS[kind]}, goal {g}')
                for n in rng.choice(check,size=min(12,len(check)),replace=False):
                    hold_rows.append((int(n),g,kind,0,-1))
        self.conflicts = []
        held_pairs = 0
        for n in np.flatnonzero((self.groups==0).any(1) & (self.groups==1).any(1)):
            for g_move in np.flatnonzero(self.groups[n]==0):
                for g_turn in np.flatnonzero(self.groups[n]==1):
                    if self.train_mask[n]:
                        self.conflicts.append((int(n),int(g_move),int(g_turn)))
                    else:
                        held_pairs += 1
                        hold_rows.extend(((n,g_move,0,held_pairs,-1),(n,g_turn,1,held_pairs,-1)))
        if not self.conflicts:
            raise ValueError('No certified same-pose goal-dependent move/turn comparisons')
        self.catalog_info = dict(schema='certified_native_routes_v1', geometry_sha256=catalog_digest.hexdigest(),
            held_out_observation_cells=self.held.tolist(), matched_move_turn_cases=len(self.conflicts),
            held_out_matched_move_turn_cases=held_pairs,
            train_counts={name:[len(self.pool[kind,g]) for g in range(len(self.goals))]
                          for kind,name in enumerate(GROUPS)},
            holdout_count=len(hold_rows), sample_unit='individual state and goal')
        self.vision_features = torch.cat([vision(room.rgb[np.arange(a,min(a+32,len(cells)))])
                                          for a in range(0,len(cells),32)]).detach()
        self.holdout_batch = self._batch(hold_rows,rng,None,None,{},holdout=True)

    def geometry_state_dict(self):
        return self.dynamic.graph.state_dict() if self.dynamic is not None else None

    def load_geometry_state_dict(self,state):
        if self.dynamic is not None:
            if state is None:
                raise ValueError('Missing geometry for dynamic native route supervision')
            self.dynamic.graph.load_state_dict(state)

    def _visited(self, rollout, active):
        if rollout is None:
            return {}, None
        def host(key):
            return rollout[key].detach().cpu().numpy()
        history, goal, mask = host('state_node_ids'), host('goal_index'), host('allowed')
        node = history[:,-1]
        anchored = (node >= 0) & (node < len(self.labels))
        valid = np.isin(goal,active) & (~np.isin(history//24,self.held)).all(1)
        safe_node = np.clip(node,0,len(self.labels)-1)
        kind = np.where(anchored,self.groups[safe_node,goal],-1)
        bits = np.where(anchored,self.labels[safe_node,goal],0)
        cost = np.where(anchored,self.costs[safe_node,goal],INF)
        # At any native near pose, turning in place takes the minimum possible
        # heading corrections. Translation never changes yaw, and adds a step.
        dynamic_near = ~anchored & (host('distance_before') <= 1.) & (node>=0)
        gap = (self.goals[goal]%24 - node%24) % 24
        k = np.minimum(gap,24-gap)
        dynamic_code = np.where(k<=1,16,np.where(gap==12,12,np.where(gap<12,8,4)))
        bits = np.where(dynamic_near,dynamic_code,bits)
        kind = np.where(dynamic_near,np.where(k<=1,3,2),kind)
        cost = np.where(dynamic_near,1+np.maximum(0,k-1),cost)
        legal_bits = mask.astype(int) @ (1<<np.arange(5))
        valid &= (kind>=0) & ((bits & legal_bits)==bits) & (host('episode_step_before')+cost <= self.limit)
        views = {(j,g):np.flatnonzero(valid & (kind==j) & (goal==g))
                 for j in range(4) for g in active}
        return views,(node,bits)

    @torch.no_grad()
    def _batch(self, rows, rng, rollout, visit_data, metadata, holdout=False):
        node, g, kind, pair_id, vid = (np.asarray(x,np.int64) for x in zip(*rows))
        fake_node = np.clip(node,0,len(self.labels)-1)
        code = self.labels[fake_node,g].copy()
        dev = self.vision_features.device
        def ids(x):
            return torch.as_tensor(x,device=dev,dtype=torch.long)
        # Fallback histories are genuine in-place yaw sequences, including
        # reset padding. Same-pose goal conflicts share exactly the same frames.
        shifts = rng.choice((-1,1),size=(len(rows),3))
        pad = rng.integers(0,4,len(rows))
        shifts[np.arange(3)[None,:] < pad[:,None]] = 0
        for key in np.unique(pair_id[pair_id>0]):
            members = np.flatnonzero(pair_id==key)
            shifts[members] = shifts[members[0]]
        offsets = np.zeros((len(rows),4),np.int64)
        offsets[:,:3] = -np.cumsum(shifts[:,::-1],axis=1)[:,::-1]
        history = fake_node[:,None]//24*24 + (fake_node[:,None]%24 + offsets)%24
        state = self.vision_features[ids(history)]
        allowed = torch.ones((len(rows),5),device=dev,dtype=torch.bool)
        actual = np.flatnonzero(vid>=0)
        if len(actual):
            selected = vid[actual]
            code[actual] = visit_data[1][selected]
            state[ids(actual)] = rollout['state'][ids(selected)]
            allowed[ids(actual)] = rollout['allowed'][ids(selected)]
        target = self.vision_features[ids(self.goals[g])][:,None,:].expand(-1,4,-1)
        optimal = torch.as_tensor((code[:,None] & (1<<np.arange(5)))!=0,device=dev)
        if not bool(optimal.any(dim=1).all()) or bool((optimal & ~allowed).any()):
            raise RuntimeError('Invalid certified route target or mask')
        comparison = allowed.clone()
        dynamic_by_index=metadata.pop('_dynamic_by_index',{})
        if dynamic_by_index:
            dynamic_meta=metadata['dynamic_route']
            for row in actual:
                cert=dynamic_by_index.get(int(vid[row]))
                if cert is None:
                    continue
                comparison[row]=torch.as_tensor([bool(cert.competitors & (1<<a)) for a in range(5)],device=dev)
                dynamic_meta['selected']+=1
                dynamic_meta['full' if cert.complete else 'partial']+=1
        meta = dict(metadata, samples=len(rows), visited=len(actual), matched_goal_pairs=int(pair_id.max(initial=0)),
                    group_counts=np.bincount(kind,minlength=4).tolist(), held_out=holdout)
        return RouteBatch(state,target,allowed,optimal,ids(kind),ids(g),meta,ids(pair_id),comparison)

    def round_pairs(self, round_number, count, *, active_goal_ids, rollout=None):
        active = tuple(int(g) for g in active_goal_ids)
        if set(active) != set(range(len(self.goals))) or len(set(active))!=len(active) or count < 4:
            raise ValueError('Kitchen route sampling requires all five goals and at least four rows')
        rng = np.random.default_rng(np.random.SeedSequence([self.seed,round_number,97014]))
        views, visit_data = self._visited(rollout,active)
        rows, budgets = [], np.full(4,count//4,np.int64)
        budgets[:count%4] += 1
        dynamic = {}
        dynamic_metrics = {}
        if self.dynamic is not None and rollout is not None and 'state_pose' in rollout:
            from .route_dynamic import dynamic_visits
            dynamic,dynamic_metrics=dynamic_visits(self.dynamic,rollout,active,set(self.held.tolist()),
                self.goals,round_number,self.seed,self.dynamic_queries)
        pairs = min(count//8, len(self.conflicts))
        for k,index in enumerate(rng.choice(len(self.conflicts),size=pairs,replace=False),start=1):
            n,a,b = self.conflicts[index]
            rows.extend(((n,a,0,k,-1),(n,b,1,k,-1)))
        budgets[:2] -= pairs
        # Use distinct genuine visits before supplementing with legacy anchors.
        # Reserve room in both distance groups for ordinary on-policy examples.
        if dynamic:
            goal_cpu=rollout['goal_index'].detach().cpu().numpy()
            real_poses=rollout['state_pose'].detach().cpu().numpy()
            for j in (0,1):
                budget=min(int(budgets[j]), self.dynamic_slots//2)
                by_goal={g:[i for i,c in dynamic.items() if c.kind==j and goal_cpu[i]==g] for g in active}
                for g,pool in by_goal.items():
                    rng.shuffle(pool)
                    # Physical state+goal, not transient IDs. At most two
                    # distinct four-frame visits per pose can supervise a round.
                    used_pose={}
                    kept=[]
                    for i in pool:
                        pk=tuple(np.round(real_poses[i],5))
                        if used_pose.get(pk,0)<2:
                            kept.append(i)
                            used_pose[pk]=used_pose.get(pk,0)+1
                    by_goal[g]=kept
                while budget>0 and any(by_goal.values()):
                    for g in rng.permutation(active):
                        if by_goal[g] and budget:
                            i=by_goal[g].pop()
                            visit_data[1][i]=dynamic[i].winners
                            rows.append((int(visit_data[0][i]),int(g),j,0,i))
                            budget-=1
                            budgets[j]-=1
        for j in range(4):
            # Fill each group by goal to compensate for variable route coverage.
            order = list(rng.permutation(active))
            for i in range(budgets[j]):
                g = int(order[i%len(order)])
                candidates = views.get((j,g),())
                if len(candidates) and rng.random()<.5:
                    ix = rng.choice(candidates)
                    rows.append((int(visit_data[0][ix]),g,j,0,int(ix)))
                else:
                    rows.append((int(rng.choice(self.pool[j,g])),g,j,0,-1))
        rng.shuffle(rows)
        return self._batch(rows,rng,rollout,visit_data,dict(round=round_number,seed=self.seed,dynamic_route=dynamic_metrics,
                                                            _dynamic_by_index=dynamic))

    def measure_holdout(self, model):
        from .route_loss import measure_routes
        return measure_routes(model,self.holdout_batch)


