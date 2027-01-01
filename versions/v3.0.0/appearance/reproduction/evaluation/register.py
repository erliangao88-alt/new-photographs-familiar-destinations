import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path

def cardinal_distance(scene,rec):
    with np.load(rec['cardinal']) as v:
        trans=v['transitions']; cells=np.arange(len(trans))//4
        target=trans[:,:2].reshape(-1)//4
        src=np.repeat(cells,2); keep=src!=target
        a=coo_matrix((np.ones(keep.sum()),(src[keep],target[keep])),shape=(len(cells)//4,len(cells)//4)).tocsr()
        d=shortest_path(a,directed=False,unweighted=True)*.25
        assert np.isfinite(d).all()
        return d

