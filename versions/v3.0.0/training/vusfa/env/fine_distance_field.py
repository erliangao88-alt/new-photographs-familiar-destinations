"""Continuous obstacle-aware distance on a fine native-capsule survey of a fixed room.

Within the reconstructed polygon the shortest route is a straight segment or
a chain of visible reflex vertices. Both arbitrary real poses and reset anchors
use exactly the same field; no displacement or reward is clamped.
"""
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.sparse.csgraph import dijkstra
import shapely
from shapely.ops import nearest_points
from .protocol import sha256


from .paths import ANCHOR_ROOT

FOLDER=ANCHOR_ROOT


class DistanceFieldError(ValueError):
    def __init__(self, message, **context):
        super().__init__(message)
        self.distance_context = context


def verify_distance_fields(scenes, folder=FOLDER):
    """Verify the receipts, all source artifacts and every start/goal lookup."""
    folder=Path(folder)
    manifest=json.loads((folder/'distance_manifest.json').read_bytes())
    if manifest.get('schema') != 2:
        raise ValueError('Incompatible 15-degree field manifest.')
    audit=json.loads((folder/'distance_audit.json').read_bytes())
    if audit.get('schema')!=1:
        raise ValueError('Unexpected native field audit schema.')
    for scene in scenes:
        dependencies=manifest['scenes'][scene]
        observed=audit['rooms'][scene]
        if (observed['scene']!=scene or observed['pass'] is not True
                or observed['field_sha256']!=dependencies['field']
                or observed['survey_sha256']!=dependencies['survey']
                or observed['distance_field_sha256']!=dependencies['distances']
                or observed['transitions']<1000 or observed['all_goal_checks']!=5*observed['transitions']
                or observed['all_goal_exceedances_2mm']!=0 or observed['dist_shorter_than_euclid']!=0
                or not 0<=observed['all_goal_max_step_bound_excess_m']<=.002
                or not 0<=observed['all_goal_max_euclid_bound_excess_m']<=.002
                or not 0<=observed['turn_or_block_max_distance_change']<=.002
                or not 0<=observed['max_distance_excess_on_clear_m']<=.002
                or min(observed['clear_capsule_segments'],observed['blocked_capsule_segments'],
                       observed['free_translations'],observed['blocked_translations'],observed['rotations'],
                       observed['range_crossings_1m'])<1):
            raise ValueError(f'{scene}: native distance acceptance does not qualify this field.')
        expected={'anchors':'.json','survey':'.survey.npz','field':'.field.npz','distances':'.distances.npz'}
        if 'barriers' in dependencies:
            expected['barriers']='.barriers.json'
        if 'boundary' in dependencies:
            expected['boundary']='.boundary.npz'
            local=observed.get('local_boundary',{})
            if (local.get('boundary_sha256')!=dependencies['boundary'] or local.get('pass') is not True
                    or min(local.get(k,0) for k in ('free','blocked','turns','rejected_landings','native_ingress'))<=0
                    or local.get('all_goal_checks',0)!=5*local.get('transitions',0)
                    or local.get('max_step_excess_m',float('inf'))>.002
                    or local.get('max_euclid_excess_m',float('inf'))>.002):
                raise ValueError(f'{scene}: missing local boundary qualification.')
        if set(dependencies)!=set(expected):
            raise ValueError(f'{scene}: unexpected field dependencies.')
        for key,suffix in expected.items():
            if sha256(folder/(scene+suffix))!=dependencies[key]:
                raise ValueError(f'{scene}: changed field dependency {key}.')
        meta=json.loads((folder/(scene+'.json')).read_bytes())
        goals=np.asarray(meta['goal_pose_indices'])
        source=folder/(scene+'.survey.npz')
        with np.load(source,allow_pickle=False) as survey:
            n=int(meta['anchor_count'])//24
            h=float(survey['spacing'])
            deficit=(int(survey['adjacent_edges'])-int(survey['native_edges'])
                     if 'native_edges' in survey.files else 0)
            if h!=.025 or len(survey['indices'])<n:
                raise ValueError(f'{scene}: bad capsule survey resolution or coverage.')
        if deficit:
            b=json.loads((folder/(scene+'.barriers.json')).read_bytes())
            if (not b['checked_both_directions'] or b['survey_sha256']!=dependencies['survey']
                    or b['directed_missing']!=deficit or 2*len(b['barriers'])!=deficit):
                raise ValueError(f'{scene}: unresolved adjacency discrepancy in native survey.')
        with np.load(folder/(scene+'.field.npz'),allow_pickle=False) as f:
            if (int(f['schema'])!=2 or str(f['pose_sha256'])!=meta['pose_sha256']
                    or str(f['player'])!=json.dumps(meta['player_sha256'],sort_keys=True)
                    or float(f['spacing'])!=h or str(f['barriers_sha256'])!=dependencies.get('barriers','')
                    or ('boundary' in dependencies and str(f['boundary_sha256'])!=dependencies['boundary'])
                    or str(f['survey_sha256'])!=dependencies['survey']):
                raise ValueError(f'{scene}: frozen native field provenance mismatch.')
        with np.load(folder/(scene+'.distances.npz'),allow_pickle=False) as f:
            d=f['distances_m']
            if (int(f['schema'])!=2 or str(f['poses_sha256'])!=meta['pose_sha256']
                    or str(f['field_sha256'])!=dependencies['field']
                    or not np.array_equal(f['goal_pose_indices'],goals) or d.shape!=(n,len(goals))
                    or not np.isfinite(d).all() or (d<0).any()
                    or not np.allclose(d[goals//24,np.arange(len(goals))],0.)
                    or float(f['max_native_cardinal_delta_m'])>.255):
                raise ValueError(f'{scene}: invalid distance lookup for a qualified native goal.')
    return manifest


def _visible(poly, start, ends):
    starts=np.broadcast_to(start,ends.shape)
    segments=shapely.linestrings(np.stack((starts,ends),axis=1))
    return shapely.covers(poly,segments) | np.all(starts == ends,axis=1)


def prepare_polygon(indices,barriers):
    # Work in index space to preserve exact alignment of every sample boundary.
    rectangles=[]
    for z in np.unique(indices[:,1]):
        xs=np.sort(indices[indices[:,1]==z,0])
        for row in np.split(xs,np.flatnonzero(np.diff(xs)>1)+1):
            rectangles.append(shapely.box(row[0]-.5,z-.5,row[-1]+.5,z+.5))
    poly=shapely.union_all(rectangles).simplify(0.)
    for start,end in barriers:
        start,end=np.array(start),np.array(end)
        mid=(start+end)*.5
        # The native sweep failed across this adjacent sample boundary. Insert
        # an obstacle covering the shared face, without discarding either center.
        half=np.where(start==end,.5,.125)
        poly=poly.difference(shapely.box(*(mid-half),*(mid+half)))
    if poly.geom_type!='Polygon' or not poly.is_valid:
        raise ValueError('Native capsule survey must form a single valid navigable component.')
    return shapely.orient_polygons(poly,exterior_cw=False)


class CollisionField:
    def __init__(self,poly,vertices,graph,origin,spacing):
        self.poly,self.vertices,self.graph=poly,vertices,graph
        self.origin,self.spacing=origin,float(spacing)
        self._goal_routes={}
        shapely.prepare(self.poly)

    @classmethod
    def construct(cls,indices,origin,spacing,barriers=(),boundary_mesh=None):
        poly=prepare_polygon(indices,barriers)
        if boundary_mesh is not None:
            world_points,triangles=boundary_mesh
            points=(np.asarray(world_points)-origin)/spacing
            additions=shapely.polygons(points[np.asarray(triangles)])
            poly=shapely.union_all([poly,shapely.union_all(additions)]).simplify(0.)
            if poly.geom_type!='Polygon' or not poly.is_valid:
                raise ValueError('Native boundary refinement must join the original walkable component.')
            poly=shapely.orient_polygons(poly,exterior_cw=False)
        vertices=[]
        for ring in (poly.exterior,*poly.interiors):
            corners=np.array(ring.coords)[:-1]
            incoming=corners-np.roll(corners,1,axis=0)
            outgoing=np.roll(corners,-1,axis=0)-corners
            cross=incoming[:,0]*outgoing[:,1]-incoming[:,1]*outgoing[:,0]
            vertices.extend(corners[cross < 0.])
        vertices=np.asarray(vertices,float).reshape(-1,2)
        graph=np.zeros((len(vertices),len(vertices)))
        shapely.prepare(poly)
        for i in range(len(vertices)-1):
            ends=vertices[i+1:]
            edges=np.linalg.norm(ends-vertices[i],axis=1)*_visible(poly,vertices[i],ends)
            graph[i,i+1:]=edges
            graph[i+1:,i]=edges
        return cls(poly,vertices,graph,origin,spacing)

    def _project(self,x):
        p=shapely.Point(x)
        if self.poly.covers(p):
            return x,0.
        boundary=nearest_points(p,self.poly)[1]
        pos=np.asarray(boundary.coords[0])
        offset=float(np.linalg.norm(pos-x))
        if offset>2.:
            point=self.origin+x*self.spacing
            raise DistanceFieldError(
                f'Native pose {point} is {offset*self.spacing:.6f} m outside the walkable domain.',
                point_xz_m=point.tolist(), nearest_xz_m=(self.origin+pos*self.spacing).tolist(),
                projection_offset_m=offset*self.spacing, limit_m=2*self.spacing)
        if not self.poly.covers(boundary):
            # GEOS can round an interpolated point on a sloping boundary just
            # outside the polygon. Recover on this edge's inward normal only.
            ulp = np.spacing(max(1., *np.abs(self.poly.bounds)))
            inward = (pos - x) / offset if offset else np.zeros(2)
            if offset and self.poly.distance(boundary) <= 8 * ulp:
                closest = np.nextafter(pos, pos + inward)
                for candidate in (closest, *(pos + n * ulp * inward for n in (1, 2, 4, 8))):
                    if self.poly.covers(shapely.Point(candidate)):
                        return candidate, float(np.linalg.norm(candidate - x))
            raise DistanceFieldError(
                'Nearest boundary point could not be represented inside the walkable polygon.',
                point_xz_m=(self.origin + x * self.spacing).tolist(),
                nearest_xz_m=(self.origin + pos * self.spacing).tolist(),
                projection_offset_m=offset * self.spacing)
        return pos,offset

    def _goal(self,goal):
        key=tuple(goal)
        if key not in self._goal_routes:
            x,extra=self._project(goal)
            n=len(self.vertices)
            graph=np.zeros((n+1,n+1))
            graph[:n,:n]=self.graph
            graph[n,:n]=graph[:n,n]=np.linalg.norm(self.vertices-x,axis=1)*_visible(self.poly,x,self.vertices)
            weights=dijkstra(graph,directed=False,indices=n)
            self._goal_routes[key]=(np.vstack((self.vertices,x)),weights+extra)
        return self._goal_routes[key]

    def many(self,poses,goals):
        starts=(np.asarray(poses)[:,[0,2]]-self.origin)/self.spacing
        targets=(np.asarray(goals)[:,[0,2]]-self.origin)/self.spacing
        ret=[]
        for i,(start,target) in enumerate(zip(starts,targets,strict=True)):
            try:
                v,w=self._goal(target)
                x,extra=self._project(start)
            except DistanceFieldError as exc:
                exc.distance_context.update(query_index=i,query_start_xz_m=(self.origin+start*self.spacing).tolist(),
                                            query_goal_xz_m=(self.origin+target*self.spacing).tolist())
                raise
            if np.linalg.norm(start-target)<1e-5:
                ret.append(0.)
                continue
            # Always evaluate direct sight first; most samples are in open rooms.
            if _visible(self.poly,x,v[-1:])[0]:
                ret.append((extra+w[-1]+np.linalg.norm(x-v[-1]))*self.spacing)
                continue
            total=w+np.linalg.norm(v-x,axis=1)
            ordered=np.argsort(total,kind='stable')
            for group in np.array_split(ordered, max(1,(len(ordered)+15)//16)):
                visible=group[_visible(self.poly,x,v[group])]
                if len(visible) and np.isfinite(total[visible[0]]):
                    ret.append((extra+total[visible[0]])*self.spacing)
                    break
            else:
                raise DistanceFieldError(
                    f'Qualified pose has no path to goal {target}.', query_index=i,
                    query_start_xz_m=(self.origin + start * self.spacing).tolist(),
                    query_goal_xz_m=(self.origin + target * self.spacing).tolist(),
                    projected_start_xz_m=(self.origin + x * self.spacing).tolist(),
                    projection_offset_m=extra * self.spacing)
        return np.asarray(ret,np.float32)


@lru_cache(maxsize=5)
def load_field(scene):
    data_path=FOLDER/(scene+'.field.npz')
    meta=json.loads((FOLDER/(scene+'.json')).read_bytes())
    with np.load(data_path,allow_pickle=False) as f:
        if (int(f['schema'])!=2 or str(f['pose_sha256'])!=meta['pose_sha256'] or
                str(f['player'])!=json.dumps(meta['player_sha256'],sort_keys=True)):
            raise ValueError(f'Mismatched continuous distance field for {scene}.')
        return CollisionField(shapely.from_wkb(f['boundary'].tobytes()),
                              f['vertices'],f['graph'],f['origin'],float(f['spacing']))
