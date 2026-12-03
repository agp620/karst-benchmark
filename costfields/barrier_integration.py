"""Integrate the functional weak layer on each graph edge."""
import numpy as np
from geology.slab import window_interval
from routing.intersections import segments


def estimate(field,a,b,n):
    e,t,w,u,labels,f=segments(field,a,b,n)
    lo,hi=window_interval(a,b,field.radius,field.window_center)
    excluded=np.maximum(np.minimum(t+w/2,hi[e])-np.maximum(t-w/2,lo[e]),0)
    # A planar edge lying exactly on a horizon is a boundary, handled by the width test.
    midpoint=a[e]+t[:,None]*(b-a)[e]
    # Use the inferred unit for the integral; only handle a segment lying on a boundary.
    value,_=field(midpoint)
    flat=np.isclose((b[:,2]-a[:,2])-field.slope*(b[:,0]-a[:,0]),0,atol=1.e-12)
    tangent=flat[e]&np.isclose(np.abs(value),field.h/2,atol=1.e-10,rtol=0)
    return np.bincount(e,weights=np.maximum(w-excluded,0)*(u==field.weak_rank)*~tangent,minlength=len(a)),labels
