"""Native-verified route witnesses from real continuous poses in the kitchen.

A goal search on a restricted translation grid only proposes paths. Native replay
supplies upper bounds, an obstacle-free relaxation supplies lower bounds for
every possible first action. A missing certificate never becomes an action label.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass

import numpy as np
import shapely

from vusfa.env.fine_distance_field import load_field

DIRECTIONS = np.stack((np.sin(np.arange(24)*np.pi/12),
                       np.cos(np.arange(24)*np.pi/12)), axis=1)


def pose_key(pose):
    return (*np.round(np.asarray(pose,dtype=np.float64)[:3], 5).tolist(), round(float(pose[3])/15) % 24)


def yaw_distance(h, goal):
    gap = abs(h - goal) % 24
    return min(gap, 24-gap)


def lower_cost(position, heading, target, target_heading):
    # A witness can beat this relaxed bound but never invalidate it. Allow
    # endpoint, native displacement and distance-field error in the safe direction.
    remaining = max(0., np.linalg.norm(position-target) - 1.005)
    return int(np.ceil(remaining/.252)) + max(0,yaw_distance(heading,target_heading)-1) + 1


def candidate_route(pose, goal_pose, field, max_length=52):
    """Find a short path on a 0.25m grid rotated to this robot's initial yaw."""
    xz, goal = pose[[0,2]], goal_pose[[0,2]]
    base, final = round(float(pose[3])/15)%24, round(float(goal_pose[3])/15)%24
    axes = .25*DIRECTIONS[[base,(base+6)%24]]
    ext = np.array(field.poly.bounds).reshape(2,2)*field.spacing + field.origin
    corners = np.array([[x,z] for x in ext[:,0] for z in ext[:,1]])
    grid_corners = (corners-xz) @ axes.T / .0625
    low = np.minimum(np.floor(grid_corners.min(0)).astype(int)-1,0)
    high = np.maximum(np.ceil(grid_corners.max(0)).astype(int)+1,0)
    shape = tuple(high-low+1)
    ij = np.indices(shape).reshape(2,-1).T + low
    world = xz + ij@axes
    points = (world-field.origin)/field.spacing
    # Survey geometry is a proposal only. A native replay checks every translation.
    inside = shapely.covers(field.poly,shapely.points(points))
    good = np.flatnonzero(inside & (np.linalg.norm(world-goal,axis=1) <= .9999))
    if not len(good):
        return []
    destinations = np.tile(pose,(len(good),1)); destinations[:,[0,2]]=world[good]
    distances=field.many(destinations,np.tile(goal_pose,(len(good),1)))
    terminal = set(good[distances<=.9999].tolist())
    if not terminal:
        return []
    delta = (shape[1],1,-shape[1],-1)
    neighbors = np.full((len(ij),4),-1,dtype=np.int32)
    for k,offset in enumerate(delta):
        ids=np.flatnonzero(inside)
        other=ids+offset
        valid=(other>=0)&(other<len(ij))
        ids,other=ids[valid],other[valid]
        valid=inside[other] & (np.abs(ij[ids]-ij[other]).sum(1)==1)
        ids,other=ids[valid],other[valid]
        if len(ids):
            ok=shapely.covers(field.poly,shapely.linestrings(np.stack((points[ids],points[other]),1)))
            neighbors[ids[ok],k]=other[ok]
    start_cell=int(np.ravel_multi_index(tuple(-low),shape))
    source=(start_cell,base)
    queue=deque([(source,0)]); parent={source:None}
    while queue:
        item,depth=queue.popleft()
        n,h=item
        if n in terminal and yaw_distance(h,final)<=1:
            actions=[4]
            while parent[item] is not None:
                item, action=parent[item]; actions.append(action)
            return actions[::-1]
        if depth+1>=max_length:
            continue
        options=[(2,n,(h-1)%24),(3,n,(h+1)%24)]
        if (h-base)%6==0:
            k=(h-base)%24//6
            options.extend(((0,int(neighbors[n,k]),h),(1,int(neighbors[n,(k+2)%4]),h)))
        for action, dest, hh in options:
            child=(dest,hh)
            if dest>=0 and child not in parent:
                parent[child]=(item,action)
                queue.append((child,depth+1))
    return []


@dataclass(frozen=True)
class Certificate:
    winners: int
    competitors: int
    cost: int
    kind: int
    complete: bool


def certify_first(pose, goal_pose, actions, blocked, allowed, remaining):
    if not actions or len(actions)>remaining or not allowed[actions[0]]:
        return None
    return certify_witness(pose,goal_pose,actions[0],len(actions),blocked,allowed)


def certify_witness(pose, goal_pose, first, cost, blocked, allowed):
    h=round(float(pose[3])/15)%24; gh=round(float(goal_pose[3])/15)%24
    xz,goal=pose[[0,2]],goal_pose[[0,2]]
    # Non-cardinal alternatives remain eligible competitors. For translations
    # not measured by Unity consider both successful movement and collision.
    lower={}
    for a in range(4):
        if not allowed[a]:
            continue
        hh=(h+(a==3)-(a==2))%24
        possible=[xz]
        if a<2 and not blocked.get(a,False):
            possible.append(xz+(.25 if a==0 else -.25)*DIRECTIONS[h])
        lower[a]=1+min(lower_cost(pos,hh,goal,gh) for pos in possible)
    if first>=4:
        return None
    known_worse={a for a,v in lower.items() if v>cost}
    # In a deterministic scene a confirmed self-loop cannot be an optimal
    # first action when a successful continuation exists. Marking it worse
    # than this SPECIFIC witness requires a bound, so only exclude from the
    # complete set if all remaining viable actions have been resolved.
    unresolved=set(lower)-known_worse-{first}
    full=not (unresolved - {a for a in unresolved if blocked.get(a,False)})
    if full:
        return Certificate(1<<first,sum(1<<a for a in np.flatnonzero(allowed)),cost,int(first>=2),True)
    if known_worse:
        compare={first}|known_worse
        return Certificate(1<<first,sum(1<<a for a in compare),cost,int(first>=2),False)
    # No winning first action proved. Suppress only actually confirmed,
    # allowed colliding translations. Keep every other movement open.
    bad={a for a in lower if blocked.get(a,False)}
    good=set(lower)-bad
    if bad and good:
        return Certificate(sum(1<<a for a in good),sum(1<<a for a in lower),cost,int(first>=2),False)
    return None


class NativeWitnessPlanner:
    def __init__(self, room, capacity=8192):
        self.room=room
        self.field=load_field(room.scene)
        self.capacity=capacity
        self.cache=OrderedDict()
        self.native_edges=0
        self.certified_paths=[]
        from .route_graph import WitnessGraph
        self.graph=WitnessGraph(room,8192)

    def verify(self, pose, goal, actions):
        if not actions or actions[-1]!=4:
            return None
        current=np.asarray(pose,dtype=np.float64).copy()
        path=[current.copy()]
        blocked_first={}
        # Check one-step alternative collisions at the actual start.
        actual,hits,_,_=self.room.service.step_many(np.stack((current,current)),np.array([0,1]))
        self.native_edges+=2
        blocked_first={a:bool(hits[a]) for a in (0,1)}
        for action in actions[:-1]:
            if action in (2,3):
                current[3]=(current[3]+(15 if action==3 else -15))%360.
            else:
                if len(path)==1:
                    after,hit=actual[action],hits[action]
                else:
                    observations,h,_,_=self.room.service.step_many(current[None],np.array([action]))
                    self.native_edges+=1
                    after,hit=observations[0],h[0]
                if hit:
                    return None
                before_heading=round(float(current[3])/15)%24
                expected=.25*(1 if action==0 else -1)*DIRECTIONS[before_heading]
                if (np.max(np.abs(after[[0,2]]-current[[0,2]]-expected))>.001
                        or yaw_distance(round(float(after[3])/15)%24,before_heading)>0):
                    raise ValueError('Route teacher native edge violates movement bounds')
                current=after.astype(np.float64)
            path.append(current.copy())
        goal_pose=self.room._anchors[int(self.room.goal_pose_indices[goal])]
        distance=float(self.field.many(current[None],goal_pose[None])[0])
        if distance>1. or abs((current[3]-goal_pose[3]+180)%360-180)>25.:
            return None
        return path,blocked_first

    def query(self, pose, goal, max_length=52):
        key=(pose_key(pose),goal)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        target=self.room._anchors[int(self.room.goal_pose_indices[goal])]
        actions=candidate_route(pose,target,self.field,max_length)
        checked=self.verify(pose,goal,actions)
        if checked:
            path,blocked=checked
            self.certified_paths.append((goal,actions,path))
            for j,p in enumerate(path[:-1]):
                if j and (pose_key(p),goal) in self.cache:
                    continue
                self.cache[(pose_key(p),goal)]=(tuple(actions[j:]),blocked if j==0 else {})
        else:
            self.cache[key]=None
        while len(self.cache)>self.capacity:
            self.cache.popitem(last=False)
        return self.cache.get(key)

def dynamic_visits(planner, rollout, active, held, goals, round_number, seed, queries):
    """Bounded current-rollout search, stratified by goal and spatial density."""
    from scipy.spatial import cKDTree
    get=lambda key: rollout[key].detach().cpu().numpy()
    history=get('state_node_ids')
    poses=get('state_pose')
    goal=get('goal_index')
    mask=get('allowed')
    distance=get('distance_before')
    remaining=planner.room.max_steps-get('episode_step_before')
    anchors=planner.room._anchors
    coords=anchors[::24][:,[0,2]]
    tree=cKDTree(coords)
    ids=history[:,-1]
    unique,first,inv=np.unique(ids,return_index=True,return_inverse=True)
    positions=dict(zip(unique,poses[first]))
    if 'next_state_node_ids' in rollout:
        nextids=get('next_state_node_ids')[:,-1]
        un,ix=np.unique(nextids,return_index=True)
        positions.update(zip(un,get('next_pose')[ix]))
    all_ids=np.unique(history)
    dynamic_ids=[int(n) for n in all_ids if n>=len(anchors) and n not in positions]
    for n in dynamic_ids:
        if n//24 in planner.room._cells:
            positions[n]=planner.room._poses_at([n])[0]
    cell_of={int(n):int(n//24) for n in all_ids if 0<=n<len(anchors)}
    if positions:
        cells=tree.query(np.array(list(positions.values()))[:,[0,2]])[1]
        cell_of.update(zip(positions,cells))
    safe_ids=[n for n in all_ids if n in cell_of and cell_of[n] not in held]
    safe=np.isin(history,safe_ids).all(1)
    far=(distance>1.) & (ids>=len(anchors))
    available=np.flatnonzero(far & safe & (remaining>2))
    planner.cache.clear()  # deterministic after restoring a checkpoint
    planner.certified_paths.clear()
    before=planner.native_edges
    rng=np.random.default_rng(np.random.SeedSequence([seed,round_number,71023]))
    groups={}
    for i in available:
        key=(pose_key(poses[i]),int(goal[i]))
        groups.setdefault(key,[]).append(int(i))
    meta=dict(queries=0,witnesses=0,far_visits=int(far.sum()),trainable_visits=len(available),
              unique_visited=len(groups),eligible_visits=0,unique_eligible=0,selected=0,
              full=0,partial=0,by_goal={},native_edges=0)
    selected_goals=np.resize(rng.permutation(active),queries)
    # True failures and lane progress inform selection; they never determine
    # the winning action. Labels still require a native success witness.
    observed_hit=np.asarray(get('hit'),dtype=bool)
    lane=get('lane_id'); turn_step=get('episode_step_before')
    order=np.lexsort((np.arange(len(lane)),lane))
    repeated=np.zeros(len(lane),bool)
    if len(order)>2:
        a,b,c=order[:-2],order[1:-1],order[2:]
        same=(lane[a]==lane[c]) & (turn_step[b]==turn_step[a]+1) & (turn_step[c]==turn_step[b]+1)
        act=get('actions')
        repeated[c]=same & observed_hit[a] & observed_hit[c] & np.isin(act[b],(2,3))
    # Across rounds 2 out of 3 queries seek hard visits, every third samples
    # a fresh random unique pose. All five goals receive equal query budgets.
    used=set()
    for query_slot,g in enumerate(selected_goals):
        keys=[k for k in groups if k[1]==g and k not in used]
        if not keys:
            continue
        # Alternate occurrence-weighted hard areas and unique-pose coverage.
        visits=np.ones(len(keys))
        seek_hard=(query_slot//len(active))%2==0 if queries>=2*len(active) else (round_number+int(g))%3!=0
        if seek_hard:
            def difficulty(key):
                rows=groups[key]
                return (sum(repeated[rows]),sum(observed_hit[rows]),len(rows))
            scores=[difficulty(k) for k in keys]
            best=max(scores)
            visits=np.array([float(s==best) for s in scores])
        k=keys[int(rng.choice(len(keys),p=visits/visits.sum()))]
        used.add(k); i=groups[k][0]; meta['queries']+=1
        if planner.query(poses[i],int(g)):
            meta['witnesses']+=1
    labelled,graph_metrics=planner.graph.derive(rollout,planner,groups,poses,goals,mask,remaining)
    meta.update(graph_metrics)
    meta['eligible_visits']=len(labelled)
    meta['unique_eligible']=len({(pose_key(poses[i]),int(goal[i])) for i in labelled})
    meta['native_edges']=planner.native_edges-before
    for g in active:
        meta['by_goal'][str(g)]=dict(far_visits=int((far & (goal==g)).sum()),
            eligible_visits=int(sum(goal[i]==g for i in labelled)))
    return labelled,meta

