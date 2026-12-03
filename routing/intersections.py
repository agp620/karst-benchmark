"""Piecewise scalar integration kernel shared by the synthetic regression and example."""
import numpy as np


def sample(field, xyz):
    shape = xyz.shape[:-1]
    if getattr(field,"analytic",False):
        phi, fault = field(xyz.reshape(-1,3))
        return phi.reshape(shape),fault.reshape(shape)
    pts, inverse = np.unique(xyz.reshape(-1,3),axis=0,return_inverse=True)
    phi, fault = field(pts)
    return phi[inverse].reshape(shape),fault[inverse].reshape(shape)


def segments(field, start, end, n):
    """Bracket on a mesh, then split at *all* horizons, including sub-sample beds."""
    delta = end-start
    pos = lambda e,t: start[e]+delta[e]*t[:,None]
    t = np.linspace(0,1,n+1)
    phi, side = sample(field,start[:,None,:]+t[None,:,None]*delta[:,None,:])
    thresholds = field.thresholds
    labels = 1+(phi[:,:,None]<thresholds).sum(2)
    e = np.repeat(np.arange(len(start)),n)
    a,b = np.tile(t[:-1],len(start)),np.tile(t[1:],len(start))
    p,q = phi[:,:-1].flatten(),phi[:,1:].flatten()
    fault = (side[:,:-1]>=0)!=(side[:,1:]>=0)
    cut = fault.ravel()
    if cut.any():
        k = e[cut]; lo,hi = a[cut].copy(),b[cut].copy()
        side_lo = side[:,:-1].ravel()[cut]>=0
        for _ in range(max(1,int(np.ceil(np.log2(np.linalg.norm(delta[k],axis=1).max()/n/.05))))):
            mid = .5*(lo+hi)
            _,f = field(pos(k,mid))
            left = (f>=0)==side_lo
            lo,hi = np.where(left,mid,lo),np.where(left,hi,mid)
        pl,_ = field(pos(k,lo)); pr,_ = field(pos(k,hi))
        middle = (lo+hi)*.5
        e,a,b,p,q = (np.r_[v[~cut],left,right] for v,left,right in [
            (e,k,k),(a,a[cut],middle),(b,middle,b[cut]),(p,p[cut],pr),(q,pl,q[cut])])
    # Sort fragments by their parent interval; discontinuous scalar fields never share an interval.
    parent = [np.arange(len(e))]
    splits = [np.zeros(len(e))]
    for level in thresholds:
        hits = np.flatnonzero((np.minimum(p,q)<level)&(level<np.maximum(p,q)))
        parent.append(hits)
        splits.append((level-p[hits])/(q[hits]-p[hits]))
    parent, splits = np.concatenate(parent),np.concatenate(splits)
    sort = np.lexsort((splits,parent))
    parent,splits = parent[sort],splits[sort]
    right = np.r_[np.where(parent[:-1]==parent[1:],splits[1:],1.),1.]
    eid = e[parent]
    mid = (right+splits)*.5
    value = p[parent]+mid*(q[parent]-p[parent])
    unit = 1+(value[:,None]<thresholds).sum(1)
    loc = a[parent]+mid*(b[parent]-a[parent])
    width = (right-splits)*(b[parent]-a[parent])
    sort = np.lexsort((loc,eid))
    np.testing.assert_allclose(np.bincount(eid,weights=width,minlength=len(start)),1.,atol=1.e-9)
    return eid[sort],loc[sort],width[sort],unit[sort],labels,fault.sum(1)
