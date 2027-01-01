"""Resurvey the reported FloorPlan1 boundary with the qualified native Player.

Run from the THOR interpreter on its private desktop. The output includes
rejected landings, swept triangle edges, and independent full-length actions.
"""
import argparse
import math
from pathlib import Path

import numpy as np

from ..paths import ANCHOR_ROOT, RUNTIME_ROOT
from ..protocol import sha256
from .fine_worker import NativeFineTask, pose
from .wire import LOCOBOT_BUILD


SCENE = 'FloorPlan1'
INCIDENT = (.4762709, .9126027)


def capture(output):
    # The small additional rows and columns sample the tip, which is narrower
    # than a 25 mm cell. Include the exact reported landing in the mesh.
    xs = sorted({*(i / 160. for i in range(72, 89)), INCIDENT[0], .478, .4795})
    zs = sorted({*(i / 160. for i in range(143, 168)), INCIDENT[1], .911, .9145})
    grid = [(x, z) for z in zs for x in xs]
    task = NativeFineTask()
    try:
        task.enter(SCENE, str(RUNTIME_ROOT / 'builds' / LOCOBOT_BUILD / 'AI2THOR.exe'))
        controller = task.episode.controller
        y = float(np.load(ANCHOR_ROOT / (SCENE + '.poses.npy'), mmap_mode='r')[0, 1])

        def teleport(point, heading):
            x, z = point
            event = controller.step(action='Teleport', position=dict(x=float(x), y=y, z=float(z)),
                                    rotation=dict(x=0., y=float(heading), z=0.), horizon=0, renderImage=False)
            if event.metadata['lastActionSuccess']:
                if math.dist(pose(event)[:3], (x,y,z)) > .001:
                    raise ValueError(f'Unexpected landing {point}: {pose(event)}')
                return True
            if 'no stable capsule landing' not in event.metadata['errorMessage']:
                raise RuntimeError(event.metadata['errorMessage'])
            return False

        def sweep(source, target):
            dx, dz = np.subtract(target, source)
            yaw = math.degrees(math.atan2(dx, dz)) % 360.
            if not teleport(source, yaw):
                raise ValueError(f'Survey source no longer stable: {source}')
            event = controller.step(action='MoveAhead', moveMagnitude=float(math.hypot(dx,dz)), renderImage=False)
            reached = bool(event.metadata['lastActionSuccess'])
            expected = target if reached else source
            actual = pose(event)
            if math.dist((actual[0],actual[2]),expected) > .001:
                raise ValueError(f'Unexpected native movement {source}, {target}, {actual}')
            return reached

        accepted = np.array([teleport(point,0.) for point in grid], dtype=bool)
        print('Native stable landings', int(accepted.sum()), '/', len(grid), flush=True)
        edges = {}
        triangles = []
        def certified(i,j):
            a,b = sorted((i,j))
            if (a,b) not in edges:
                edges[a,b] = (sweep(grid[a],grid[b]), sweep(grid[b],grid[a]))
            return all(edges[a,b])
        for row in range(len(zs)-1):
            for col in range(len(xs)-1):
                ll = row*len(xs)+col
                lr,ul,ur = ll+1,ll+len(xs),ll+len(xs)+1
                # Both triangulations let three legal corners form a face at a boundary.
                for tri in ((ll,lr,ur),(ll,ur,ul),(ll,lr,ul),(lr,ur,ul)):
                    a,b,c = tri
                    if accepted[list(tri)].all() and certified(a,b) and certified(b,c) and certified(c,a):
                        center=np.mean([grid[a],grid[b],grid[c]],axis=0)
                        if teleport(center,0.): triangles.append(tri)
        print('Bidirectionally swept mesh edges',len(edges),'faces',len(triangles),flush=True)
        starts,ends,actions,blocked=[],[],[],[]
        # Actual training-sized actions from the tip and adjacent, off-mesh samples.
        for ox,oz in ((0,0),(.001,.003),(.003,.009),(.006,.02),(.007,.034),(.012,.06),(.015,.09)):
            center=np.add(INCIDENT,[ox,oz])
            if not teleport(center,0.):
                raise ValueError(f'Unsupported independent probe {center}')
            for h in range(0,360,15):
                rad=math.radians(h)
                source=center-.25*np.array([math.sin(rad), math.cos(rad)])
                if teleport(source,h):
                    admitted=sweep(source,center)
                    starts.append([source[0],y,source[1],h])
                    end=center if admitted else source
                    ends.append([end[0],y,end[1],h])
                    actions.append(0);blocked.append(not admitted)
                for act in range(4):
                    if not teleport(center,h): raise ValueError(center)
                    name=('MoveAhead','MoveBack','RotateLeft','RotateRight')[act]
                    args={'moveMagnitude':.25} if act<2 else {'degrees':15.}
                    event=controller.step(action=name,renderImage=False,**args)
                    actual=pose(event)
                    if act>=2 and not event.metadata['lastActionSuccess']: raise ValueError('Blocked rotation')
                    starts.append([center[0],y,center[1],h]);ends.append(actual)
                    blocked.append(act<2 and not event.metadata['lastActionSuccess']);actions.append(act)
        task.episode.check_layout(controller.last_event)
        np.savez_compressed(output,schema=1,scene=SCENE,anchor_sha256=sha256(ANCHOR_ROOT/(SCENE+'.json')),
                            incident=INCIDENT,points=grid,stable=accepted,edges=list(edges),edge_clear=list(edges.values()),
                            triangles=triangles,starts=starts,ends=ends,actions=actions,blocked=blocked)
        print('Wrote',output,'with',len(actions),'independent native transitions',flush=True)
    finally:
        task.episode.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    capture(parser.parse_args().output)
