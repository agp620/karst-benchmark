"""Production integration for the S0--S4 constant-lithology benchmark."""
import numpy as np
from geology.slab import window_interval
from routing.intersections import segments


def evaluate(model, a, b, subdivisions=4, *, counts=None, horizon_atol=0.):
    """Return integrated weak length and fault admission on zero-weak-length crossings."""
    if model.fold or len(model.faults)>1 or len(model.beds)>1:
        raise ValueError("This integrator covers the single planar bed controls")
    if subdivisions < 1:
        raise ValueError("At least one interval is required")
    n = len(a)
    lengths = np.linalg.norm(b-a,axis=1)
    allowed = np.ones(n,dtype=bool)
    if not model.beds or not n:
        return np.zeros(n), allowed
    bed, = model.beds
    if len(bed.windows)>1:
        raise ValueError("Expected at most one cylinder")
    low = bed.offset_m - bed.thickness_m/2
    high = bed.offset_m + bed.thickness_m/2
    # Cut a discontinuous edge into one-sided continuous pieces BEFORE interpolation.
    ids = np.arange(n)
    start = np.zeros(n)
    stop = np.ones(n)
    shift = np.zeros(n)
    normal = model.normal
    if model.faults:
        fault, = model.faults
        da = fault.signed_distance(a,model.anchor[2])
        db = fault.signed_distance(b,model.anchor[2])
        if counts is not None:
            counts["point_queries"] += 2*n
        positive = da >= 0
        crossing = positive != (db >= 0)
        k = ids[crossing]
        t = da[k]/(da[k]-db[k])
        pos = a[k]+t[:,None]*(b[k]-a[k])
        before = (pos-model.anchor) @ normal
        if counts is not None:
            counts["point_queries"] += len(pos)
        after = before-normal[2]*fault.throw_m
        allowed[k] = ((before<low)|(before>high)) & ((after<low)|(after>high))
        ids = np.r_[ids,k]
        stop[k] = t
        start = np.r_[start,t]
        stop = np.r_[stop,np.ones(len(k))]
        shift = normal[2]*fault.throw_m*np.r_[positive,~positive[k]]
    parts = stop > start
    ids,start,stop,shift = (v[parts] for v in (ids,start,stop,shift))
    delta = b-a
    x = a[ids]+start[:,None]*delta[ids]
    y = a[ids]+stop[:,None]*delta[ids]
    # Translate the positive block back into the planar stratigraphic frame.
    x = x - shift[:,None]*normal
    y = y - shift[:,None]*normal

    class PlanarField:
        analytic = True
        thresholds = np.array([high,low])
        def __call__(self, xyz):
            if counts is not None:
                counts["point_queries"] += len(xyz)
            return (xyz-model.anchor) @ normal, np.ones(len(xyz))

    e,t,w,_,_,_ = segments(PlanarField(),x,y,subdivisions)
    mid = x[e]+t[:,None]*(y[e]-x[e])
    scalar = (mid-model.anchor) @ normal
    if counts is not None:
        counts["point_queries"] += len(mid)
    weak = (scalar>=low)&(scalar<=high)
    if horizon_atol:
        first,last=(x-model.anchor)@normal,(y-model.anchor)@normal
        on_face=((abs(first-low)<=horizon_atol)&(abs(last-low)<=horizon_atol)) | (
                 (abs(first-high)<=horizon_atol)&(abs(last-high)<=horizon_atol))
        weak |= on_face[e]
    share = w*(stop-start)[e]
    if bed.windows:
        window, = bed.windows
        lo,hi = window_interval(a,b,window.radius_m,(window.x_m,window.y_m))
        g = ids[e]
        center = start[e]+t*(stop-start)[e]
        left,right = center-share/2,center+share/2
        outside = np.maximum(0,np.minimum(right,lo[g])-left) + np.maximum(0,right-np.maximum(left,hi[g]))
        share = np.where(hi[g]>lo[g],outside,share)
    total = np.bincount(ids[e],weights=share*weak,minlength=n)*lengths
    return total, allowed


def prices(lengths, weak, allowed, carbonate, weak_cost, gate):
    if np.isinf(weak_cost):
        price = np.where(weak>0,np.inf,lengths*carbonate)
    else:
        price = lengths*carbonate + weak*(weak_cost-carbonate)
    if gate:
        price[(weak==0)&~allowed] = np.inf
    return price
