"""Historical segment-level slab reference (shares cylinder clipping with the estimator)."""
import numpy as np
from geology.slab import window_interval


def weak_fraction(field,a,b):
    # Clip a segment analytically to each half-space, then to the two slab planes.
    n=len(a); dx=b[:,0]-a[:,0]; dz=b[:,2]-a[:,2]-field.slope*dx
    cross=np.divide(field.fault_x-a[:,0],dx,out=np.zeros(n),where=dx!=0).clip(0,1)
    wl,wh=window_interval(a,b,field.radius,field.window_center)
    vol=np.zeros(n)
    for lo,hi in [(np.zeros(n),cross),(cross,np.ones(n))]:
        mid=(lo+hi)/2
        c=a[:,2]-field.phase-field.slope*a[:,0]-field.throw*(a[:,0]+mid*dx>=field.fault_x)
        t1=np.divide(-field.h/2-c,dz,out=np.zeros(n),where=dz!=0)
        t2=np.divide(field.h/2-c,dz,out=np.zeros(n),where=dz!=0)
        low=np.maximum(lo,np.minimum(t1,t2)); high=np.minimum(hi,np.maximum(t1,t2))
        flat=(dz==0)&(np.abs(c)<field.h/2)
        low[flat]=lo[flat];high[flat]=hi[flat]
        vol+=np.maximum(high-low,0)-np.maximum(np.minimum(high,wh)-np.maximum(low,wl),0)
    return vol
