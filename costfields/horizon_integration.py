"""Exact weak lengths on neighbouring edges of a triangular horizon grid."""
import numpy as np
from geology.slab import window_interval


def weak_lengths(fit,a,b):
    if fit.omitted:
        return np.zeros(len(a))
    delta=b-a
    length=np.linalg.norm(delta,axis=1)
    cuts=[np.zeros(len(a)),np.full(len(a),.5),np.ones(len(a))]
    middle=(a+b)/2
    # The xy projection of a lattice neighbour lies in one cell. Its only
    # possible interior triangulation boundary occurs halfway along a diagonal.
    for start,end,offset in [(a,middle,0.),(middle,b,.5)]:
        left=fit.horizons(start[:,:2])
        right=fit.horizons(end[:,:2])
        for lower,upper in zip(left,right):
            u=start[:,2]-lower
            v=end[:,2]-upper
            frac=np.divide(u,u-v,out=np.zeros_like(u),where=u!=v)
            cuts.append(offset+.5*np.clip(frac,0,1))
    if fit.disk:
        x,y,r=fit.disk
        cuts.extend(window_interval(a,b,r,(x,y)))
    t=np.sort(cuts,axis=0)
    mid=(t[1:]+t[:-1])/2
    inside=fit.weak(a+mid[...,None]*delta)
    return ((t[1:]-t[:-1])*inside).sum(axis=0)*length
