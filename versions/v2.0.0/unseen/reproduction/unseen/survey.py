"""Build a 25 mm native capsule survey for continuous route scoring."""
import sys
import os
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
THOR=Path(os.environ["VUSFA_THOR_ROOT"]).resolve()
sys.path.insert(0,str(THOR))
from pdusf.build_vector_rooms import native_room
from pdusf.protocol import NavigationProtocol
from bridge import fine_survey_barriers

def capture(scene):
    with native_room(scene,NavigationProtocol()) as ep:
        p=ep.points[0]
        origin=np.array([p[k] for k in "xyz"])
        ep.teleport(p,0.)
        event=ep.controller.step(action="GetReachablePositions", gridSize=.025,maxStepCount=180000,
                                 renderImage=False,raise_for_failure=True)
        coords=np.array([[p["x"],p["z"]] for p in event.metadata["actionReturn"]])
        native=ep.controller.step(action="GetLocobotGridStatus",renderImage=False,raise_for_failure=True).metadata["actionReturn"]
    indices=np.rint((coords-origin[[0,2]])/.025).astype(np.int32)
    assert np.abs(indices*.025+origin[[0,2]]-coords).max()<.0001
    cells=set(map(tuple,indices.tolist()))
    adjacent=2*sum(((x+1,z) in cells)+((x,z+1) in cells) for x,z in cells)
    native_edges=native["directedEdgesTraversable"]
    assert native["reachableCells"]==len(cells) and native_edges<=adjacent
    np.savez_compressed(HERE/(scene+".survey.npz"),indices=indices,origin=origin,spacing=.025,
                        adjacent_edges=adjacent,native_edges=native_edges)
    print(scene,len(cells),adjacent-native_edges,flush=True)
    if adjacent>native_edges:
        fine_survey_barriers.FINE_ROOMS=HERE
        fine_survey_barriers.capture(scene)

if __name__=="__main__":
    for name in sys.argv[1:]:
        capture(name)
