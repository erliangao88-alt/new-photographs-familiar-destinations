"""Optional per-scene read-through cache for identical native Unity observations.

Only use a new cache directory for one run with verified identical assets.
Keys have the exact pose bytes supplied by FineRoom, the operation and the
requested action. No rounding, learned rendering or replacement transitions.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib,sqlite3,os,struct,shutil,time,json
import numpy as np

@contextmanager
def exact(folder,scene):
    from vusfa.env.fine_native import NativeFineService
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(str(folder/(scene+'.db')),timeout=90)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('PRAGMA cache_size=-24000')
    db.execute('PRAGMA wal_autocheckpoint=4096')
    db.execute('CREATE TABLE IF NOT EXISTS items(id BLOB PRIMARY KEY, val BLOB NOT NULL)')
    db.commit()
    old=NativeFineService._call
    stats={'calls':0,'hits':0,'verified':0,'different_pixels':0,'different_poses':0}
    keep=True
    def cached(self,op,poses,actions=None):
        nonlocal keep
        if self.scene!=scene or op not in ('render','step') or not len(poses):
            return old(self,op,poses,actions)
        poses=np.asarray(poses,dtype=np.float64)
        actions=None if actions is None else np.asarray(actions,dtype=np.int64)
        out=np.empty_like(poses);flags=np.empty(len(out),np.bool_);rgb=np.empty((len(out),224,224,3),np.uint8)
        new=[];check=set();keys=[]
        for ix,pose in enumerate(poses):
            key=op.encode('ascii')+pose.astype('<f8',copy=False).tobytes()+bytes([255 if actions is None else int(actions[ix])])
            keys.append(key)
            stats['calls']+=1
            entry=db.execute('SELECT val FROM items WHERE id=?',(key,)).fetchone()
            if entry is None:new.append(ix);continue
            data=entry[0]
            out[ix]=np.frombuffer(data,dtype='<f8',count=4)
            flags[ix]=data[32]!=0
            rgb[ix]=np.frombuffer(data,offset=33,dtype=np.uint8).reshape(224,224,3)
            stats['hits']+=1
            if stats['hits']<12 or stats['hits']%401==0:
                new.append(ix); check.add(ix)
        if new:
            pp,bb,ii=old(self,op,poses[new],None if actions is None else actions[new])
            inserts=[]
            for n,i in enumerate(new):
                if i in check:
                    stats['verified']+=1
                    stats['different_pixels']+=int(not np.array_equal(rgb[i],ii[n]))
                    stats['different_poses']+=int(not np.array_equal(out[i],pp[n]) or flags[i]!=bb[n])
                elif keep:inserts.append((keys[i],pp[n].astype('<f8',copy=False).tobytes()+bytes([int(bb[n])])+ii[n].tobytes()))
                out[i],flags[i],rgb[i]=pp[n],bb[n],ii[n]
            if inserts:
                if shutil.disk_usage(folder).free<85*1024**3 or (folder/(scene+'.db')).stat().st_size>29*1024**3:
                    keep=False
                else:
                    with db:db.executemany('INSERT OR IGNORE INTO items VALUES(?,?)',inserts)
        if stats['different_poses'] or stats['different_pixels']:
            raise RuntimeError('Native replies differ. Recheck this batch without the cache. '+json.dumps(stats))
        return out,flags,rgb
    NativeFineService._call=cached
    try:
        yield stats
    finally:
        NativeFineService._call=old
        db.close()
        print('exact',scene,stats,flush=True)
