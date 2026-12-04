"""Reusable geometry witnessed by native transitions; no features or policy data."""
from collections import OrderedDict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

from .route_dynamic import pose_key, certify_witness


class WitnessGraph:
    def __init__(self, room, capacity=32768):
        self.room=room
        self.capacity=capacity
        self.edges=OrderedDict()
        self.near=OrderedDict()
        self.anchors={}
        self.anchor_near={}
        anchors=room._anchors
        for cell in range(room._n_base):
            xyz=pose_key(anchors[cell*24])[:3]
            for heading in range(0,24,6):
                key=xyz+(heading,)
                old=cell*4+heading//6
                for a,end in enumerate(room._legacy_moves[old,:2]):
                    dest=pose_key(anchors[end//4*24+(end%4)*6])[:3]
                    self.anchors[key,a]=dest
            goals=tuple(g for g in range(len(room.goal_pose_indices)) if room._base_distances[cell,g]<=1.)
            if goals:
                self.anchor_near[xyz]=goals

    def state_dict(self):
        return dict(edges=list(self.edges.items()),near=list(self.near.items()))

    def load_state_dict(self,state):
        self.edges=OrderedDict(state['edges']);self.near=OrderedDict(state['near'])
        if len(self.edges)>self.capacity or len(self.near)>self.capacity:
            raise ValueError('Oversized route geometry cache')

    def observe(self,source,goal,distance,action,target):
        if distance<=.9999:
            self.near[(source[:3],goal)]=True
            self.near.move_to_end((source[:3],goal))
        if action in (0,1):
            key=(source,action)
            # Float-quantized duplicates can disagree near a boundary. Never
            # certify an ambiguous edge or collision by last-write-wins.
            destination=target[:3]
            if key not in self.edges:
                self.edges[key]=destination
            elif self.edges[key]!=destination:
                self.edges[key]=None
            self.edges.move_to_end(key)

    def derive(self, rollout, planner, groups, poses, goals, mask, remaining):
        def get(k):
            return rollout[k].detach().cpu().numpy()
        nxt=get('next_pose');act=get('actions');gg=get('goal_index')
        before=get('distance_before');after=get('distance_after')
        for i,p in enumerate(poses):
            pk=pose_key(p); qk=pose_key(nxt[i]); g=int(gg[i])
            self.observe(pk,g,before[i],int(act[i]),qk)
            if after[i]<=.9999:
                self.near[(qk[:3],g)]=True
        for g,actions,path in planner.certified_paths:
            for a,p,q in zip(actions,path,path[1:]):
                self.observe(pose_key(p),g,float('inf'),a,pose_key(q))
            self.near[(pose_key(path[-1])[:3],g)]=True
        while len(self.edges)>self.capacity:
            self.edges.popitem(last=False)
        while len(self.near)>self.capacity:
            self.near.popitem(last=False)
        edges={**self.anchors,**self.edges}
        loc={}
        def index(xyz):
            if xyz not in loc:
                loc[xyz]=len(loc)
            return loc[xyz]
        u=[];v=[];moves={}
        for (pk,a),xyz in edges.items():
            if xyz is None:
                continue
            n=index(pk[:3])*24+pk[3];m=index(xyz)*24+pk[3]
            moves[n,a]=m
            if n!=m:
                u.append(n);v.append(m)
        near={k:set(vals) for k,vals in self.anchor_near.items()}
        for xyz,g in self.near:
            near.setdefault(xyz,set()).add(g)
        for xyz in near:index(xyz)
        for pk,g in groups:index(pk[:3])
        ncell=len(loc)
        base_index=np.arange(ncell*24).reshape(-1,24)
        src=[np.array(u),base_index.ravel(),base_index.ravel()]
        dst=[np.array(v),np.roll(base_index,1,axis=1).ravel(),np.roll(base_index,-1,axis=1).ravel()]
        src[0]=src[0].astype(int);dst[0]=dst[0].astype(int)
        u=[];v=[]
        for xyz,available in near.items():
            for g in available:
                gh=int(goals[g])%24
                for da in (-1,0,1):
                    u.append(loc[xyz]*24+(gh+da)%24);v.append(ncell*24+g)
        src.append(np.array(u,int));dst.append(np.array(v,int))
        src=np.concatenate(src);dst=np.concatenate(dst)
        n=ncell*24+len(goals)
        reverse=csr_matrix((np.ones(len(src),bool),(dst,src)),shape=(n,n))
        costs=shortest_path(reverse,method='D',directed=True,unweighted=True,indices=ncell*24+np.arange(len(goals)))
        labels={};reachable=0
        for (pk,g),visits in groups.items():
            h=pk[3];cell=loc[pk[:3]]*24;n=cell+h
            successors={2:cell+(h-1)%24,3:cell+(h+1)%24}
            for a in (0,1):
                if (n,a) in moves:successors[a]=moves[n,a]
            blocked={a:True for a,m in successors.items() if a<2 and m==n}
            best={}; reach=False
            for i in visits:
                signature=tuple(mask[i])
                if signature not in best:
                    options=[(costs[g,m]+1,a) for a,m in successors.items() if m!=n and signature[a]]
                    if not options:
                        best[signature]=(None,np.inf)
                    else:
                        upper,first=min(options)
                        cert=None
                        if np.isfinite(upper):
                            cert=certify_witness(poses[i],self.room._anchors[goals[g]],first,int(upper),
                                                 blocked,mask[i])
                        best[signature]=(cert,upper)
                cert,upper=best[signature]
                if upper<=remaining[i]:
                    reach=True
                    if cert:
                        labels[i]=cert
            reachable+=len(visits) if reach else 0
        return labels,dict(graph_edges=len(self.edges),graph_positions=ncell,graph_witness_visits=reachable,
                           ambiguous_edges=sum(v is None for v in self.edges.values()))

