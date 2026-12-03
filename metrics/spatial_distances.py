"""Spatial supports of multi-inlet networks on a common physical measurement grid."""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree


def jaccard(left,right):
    common=np.intersect1d(left,right,assume_unique=True).size
    return 1-common/(len(left)+len(right)-common)


class Supports:
    def __init__(self,grid,bounds,radius,spacing,sample_step):
        self.grid=grid
        axes=[np.linspace(lo,hi,round((hi-lo)/ds)+1) for (lo,hi),ds in zip(bounds,spacing)]
        self.points=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
        self.tree=cKDTree(self.points)
        self.radius=radius
        self.spacing=sample_step
        self.buffered=lru_cache(maxsize=None)(self._capsule)

    def _capsule(self,edge):
        a,b=self.grid.a[edge],self.grid.b[edge]
        delta=b-a
        ids=np.asarray(self.tree.query_ball_point((a+b)/2,np.linalg.norm(delta)/2+self.radius+1e-9),int)
        v=self.points[ids]-a
        t=np.clip(v@delta/(delta@delta),0,1)
        keep=np.linalg.norm(v-t[:,None]*delta,axis=1)<=self.radius+1e-9
        return ids[keep]

    def describe(self,lines):
        grid=self.grid
        nodes=np.unique(np.concatenate(lines))
        ids,count=np.unique(np.concatenate([grid.edge_ids(v) for v in lines]),return_counts=True)
        buffer=np.unique(np.concatenate([self.buffered(int(e)) for e in ids]))
        le=grid.length[ids]
        n=np.ceil(le/self.spacing).astype(int)
        parent=np.repeat(np.arange(len(ids)),n)
        t=(np.arange(len(parent))-np.repeat(np.cumsum(n)-n,n)+.5)/n[parent]
        a,b=grid.a[ids],grid.b[ids]
        points=a[parent]+t[:,None]*(b-a)[parent]
        return dict(nodes=nodes,ids=ids,buffer=buffer,a=a,b=b,points=points,
                    weights=(le/n)[parent],length=le.sum(),shared=le[count>1].sum()/le.sum())


def directed(u,v):
    ab=v["b"]-v["a"]
    r=u["points"][:,None,:]-v["a"]
    t=np.clip((r*ab).sum(2)/(ab*ab).sum(1),0,1)
    d=np.linalg.norm(r-t[:,:,None]*ab,axis=2).min(1)
    order=np.argsort(d)
    weights=u["weights"][order].cumsum()
    return d[order[np.searchsorted(weights,.9*weights[-1])]]


def distances(u,v):
    return (jaccard(u["nodes"],v["nodes"]),jaccard(u["buffer"],v["buffer"]),
            max(directed(u,v),directed(v,u)))
