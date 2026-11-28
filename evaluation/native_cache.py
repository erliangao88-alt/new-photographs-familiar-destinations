"""Lossless process-serial memoization for a fixed native scene and vision checkpoint.

Keys for the native bridge include the exact float32 physical pose and action
used by FineRoom. Raw RGB and the physical return (including collision) are
compressed losslessly. Two sentinel hits for each operation are compared to a
fresh native call per process. An inconsistent renderer falls back to native.
Vision keys require bit-identical images.
"""
import hashlib
import shutil
import sqlite3
import time
import zlib
from pathlib import Path
import numpy as np
import torch
from vusfa.env.fine_native import NativeFineService
from vusfa.rollout import FrozenFeatureCache


class Store:
    def __init__(self,directory):
        self.db=sqlite3.connect(Path(directory)/'native_features_v1.sqlite')
        self.db.execute('pragma cache_size=-8192')
        self.db.execute('pragma synchronous=normal')
        self.db.execute('create table if not exists cache(k blob primary key, v blob not null) without rowid')
        self.db.commit()
        self.directory=Path(directory)
        self.check_disk_at=0
        self.writable=True
        self.pending=0
        self.counters=dict(vision_hit=0,vision_miss=0,native_hit=0,native_miss=0)

    def get(self,k):
        row=self.db.execute('select v from cache where k=?',(k,)).fetchone()
        return row[0] if row else None

    def put(self,k,v):
        if time.monotonic()>=self.check_disk_at:
            self.writable=(self.directory/'native_features_v1.sqlite').stat().st_size < 4*1024**3 and shutil.disk_usage(self.directory).free > 20*1024**3
            self.check_disk_at=time.monotonic()+30
        if self.writable:
            self.db.execute('insert or ignore into cache(k,v) values(?,?)',(k,v))
            self.pending+=1
            if self.pending>=64:
                self.db.commit(); self.pending=0

    def close(self):
        self.db.commit();self.db.close()
        print('cache',self.counters,flush=True)


class CachedFineService(NativeFineService):
    def __init__(self,scene,store):
        super().__init__(scene)
        self.store=store
        self.sentinels={}
        self.use_cache=True

    def _call(self,op,poses,actions=None):
        if not self.use_cache:
            return super()._call(op,poses,actions)
        poses=np.asarray(poses,dtype=np.float32)
        n=len(poses)
        actions=None if actions is None else np.asarray(actions)
        keys=[b'N'+p.tobytes()+bytes([255 if actions is None else int(actions[i])]) for i,p in enumerate(poses)]
        physical=np.empty((n,4),np.float32)
        blocked=np.empty(n,np.bool_)
        rgb=np.empty((n,224,224,3),np.uint8)
        missing=[]; sentinels=[]
        for i,key in enumerate(keys):
            cell=self.store.get(key)
            if cell is None:
                missing.append(i); continue
            raw=zlib.decompress(cell)
            physical[i]=np.frombuffer(raw[:16],np.float32)
            blocked[i]=bool(raw[16])
            rgb[i]=np.frombuffer(raw,np.uint8,offset=17).reshape(224,224,3)
            if self.sentinels.get(op,0)+len(sentinels)<2:
                sentinels.append(i)
        self.store.counters['native_hit']+=n-len(missing)
        self.store.counters['native_miss']+=len(missing)
        if missing or sentinels:
            req=np.array(missing+sentinels,dtype=int)
            out,hit,pics=super()._call(op,poses[req],None if actions is None else actions[req])
            for j,i in enumerate(missing):
                physical[i],blocked[i],rgb[i]=out[j],hit[j],pics[j]
                raw=out[j].astype('float32',copy=False).tobytes()+bytes([int(hit[j])])+pics[j].tobytes()
                if self.store.writable: self.store.put(keys[i],zlib.compress(raw,1))
            for j,i in enumerate(sentinels,len(missing)):
                if not (np.array_equal(out[j],physical[i]) and hit[j]==blocked[i] and np.array_equal(pics[j],rgb[i])):
                    self.use_cache=False
                    print('Native cache sentinel mismatch; switching to direct native IPC.',flush=True)
                    return super()._call(op,poses,actions)
                self.sentinels[op]=self.sentinels.get(op,0)+1
        return physical,blocked,rgb


class CachedFeatures(FrozenFeatureCache):
    def __init__(self,room,vision,batch_size,capacity,store):
        super().__init__(room,vision,batch_size,capacity)
        self.store=store

    @torch.inference_mode()
    def get(self,indices):
        keys=indices.reshape(-1).tolist()
        unseen=list(dict.fromkeys(k for k in keys if k not in self.cache))
        for start in range(0,len(unseen),self.batch_size):
            ids=unseen[start:start+self.batch_size]
            pics=self.room.rgb[torch.tensor(ids,dtype=torch.long)]
            pending=[]; hashes=[]
            for i,k in enumerate(ids):
                image=pics[i].numpy() if isinstance(pics,torch.Tensor) else pics[i]
                h=b'F'+hashlib.sha256(image).digest()
                stored=self.store.get(h)
                if stored is None:
                    pending.append(i);hashes.append(h)
                else:
                    self.cache[k]=torch.from_numpy(np.frombuffer(stored,dtype=np.float32).copy())
            self.store.counters['vision_hit']+=len(ids)-len(pending)
            self.store.counters['vision_miss']+=len(pending)
            if pending:
                encoded=self.vision(pics[pending])
                for i,h,feat in zip(pending,hashes,encoded):
                    self.cache[ids[i]]=feat.clone()
                    self.store.put(h,feat.detach().numpy().tobytes())
        return super().get(indices)
