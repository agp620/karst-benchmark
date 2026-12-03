"""Parameter perturbations and exact audits of the piecewise-planar uplift control."""
from dataclasses import replace
import numpy as np
from costfields.planar_integration import evaluate
from reference.planar_paths import exact_edges

HORIZON_ATOL=1e-11  # metres in stratigraphic coordinates, for closed-face roundoff


def interface_distance(model,points):
    """Euclidean distance from host terminals to the closed baseline weak bed."""
    bed,=model.beds
    half=bed.thickness_m/2
    separation=np.maximum(abs(model.stratigraphic_coordinate(points)-bed.offset_m)-half,0.)
    if bed.windows:
        # In S3 the remaining horizontal slab is a product of the exterior
        # of the disk and the closed vertical thickness interval.
        window,=bed.windows
        return np.hypot(separation,np.maximum(window.radius_m-window.radial_distance(points),0.))
    if not model.faults:
        return separation
    # In S4 each fault block is a horizontal slab clipped by a half-plane.
    # Its x-z boundary comprises two horizontal rays and the fault segment.
    fault,=model.faults
    x,z=points[:,0],points[:,2]
    cot=1/np.tan(np.deg2rad(fault.dip_deg))
    anchor_z=model.anchor[2]
    def fault_x(height):
        return fault.x_m-(height-anchor_z)*cot
    nearest=np.full(len(points),np.inf)
    for sign,offset in [(-1,0.),(1,fault.throw_m)]:
        low=anchor_z+bed.offset_m+offset-half
        high=low+2*half
        inside=(z>=low)&(z<=high)&(sign*(x-fault_x(z))>=0)
        nearest=np.where(inside,0.,nearest)
        for height in (low,high):
            dx=np.maximum(-sign*(x-fault_x(height)),0.)
            nearest=np.minimum(nearest,np.hypot(dx,z-height))
        projection=np.clip(low+((z-low)-cot*(x-fault_x(low)))/(1+cot**2),low,high)
        nearest=np.minimum(nearest,np.hypot(x-fault_x(projection),z-projection))
    return nearest


def weak_nodes(model,xyz):
    bed=model.beds[0]
    inside=abs(model.stratigraphic_coordinate(xyz)-bed.offset_m)<=bed.thickness_m/2+HORIZON_ATOL
    for window in bed.windows:
        inside &= window.radial_distance(xyz)>=window.radius_m
    return inside


class LocalUplift:
    def __init__(self,base,amplitude,center,width):
        self.base=base
        self.amplitude=amplitude
        self.center=np.asarray(center)
        self.width=np.asarray(width)

    def __getattr__(self,name):
        return getattr(self.base,name)

    def unwarp(self,xyz):
        p=np.asarray(xyz,dtype=float).copy()
        u=(p[...,:2]-self.center)/self.width
        p[...,2]-=self.amplitude*np.maximum(0.,1-np.max(abs(u),axis=-1))
        return p

    def weak(self,xyz):
        return self.base.weak(self.unwarp(xyz))

    def stratigraphic_coordinate(self,xyz):
        return self.base.stratigraphic_coordinate(self.unwarp(xyz))


def change(model,kind,value,cfg):
    bed=model.beds[0]
    if kind=="P1":
        bed=replace(bed,offset_m=bed.offset_m+value*model.normal[2])
    elif kind=="P2":
        bed=replace(bed,thickness_m=bed.thickness_m+value)
    elif kind=="P3":
        return replace(model,dip_deg=model.dip_deg+value[0],strike_deg=model.strike_deg+value[1])
    elif kind=="P4":
        return LocalUplift(model,value,cfg["tent_center_m"],cfg["tent_halfwidth_m"])
    elif kind in ("P5","P6"):
        w,=bed.windows
        w=replace(w,x_m=w.x_m+value[0],y_m=w.y_m+value[1]) if kind=="P5" else replace(w,radius_m=w.radius_m+value)
        bed=replace(bed,windows=(w,))
    elif kind in ("P7","P8"):
        f,=model.faults
        f=replace(f,x_m=f.x_m+value) if kind=="P7" else replace(f,throw_m=f.throw_m+value)
        return replace(model,faults=(f,))
    else:
        raise ValueError(kind)
    return replace(model,beds=(bed,))


def tent_integral(model,a,b):
    # Split at the four rim lines and the two facet diagonals. On each piece
    # inverse vertical translation is affine, hence physical length rescales exactly.
    u=(a[:,:2]-model.center)/model.width
    v=(b[:,:2]-a[:,:2])/model.width
    cuts=[np.zeros(len(a)),np.ones(len(a))]
    for start,delta in [(u[:,0]-1,v[:,0]),(u[:,0]+1,v[:,0]),(u[:,1]-1,v[:,1]),(u[:,1]+1,v[:,1]),
                        (u[:,0]-u[:,1],v[:,0]-v[:,1]),(u[:,0]+u[:,1],v[:,0]+v[:,1])]:
        cuts.append(np.clip(np.divide(-start,delta,out=np.zeros_like(start),where=delta!=0),0,1))
    t=np.sort(cuts,axis=0)
    seg,i=np.nonzero(np.diff(t,axis=0)>1e-12)
    x=a[i]+(b-a)[i]*t[seg,i,None]
    y=a[i]+(b-a)[i]*t[seg+1,i,None]
    x0,y0=model.unwarp(x),model.unwarp(y)
    weak,_=evaluate(model.base,x0,y0)
    return np.bincount(i,weights=weak*np.linalg.norm(y-x,axis=1)/np.linalg.norm(y0-x0,axis=1),minlength=len(a))


def tent_reference(model,a,b):
    # s' <= level iff s <= level OR s-K*f_j <= level for all four affine
    # roof functions f_j. Clip their 1D half-spaces independently of facet cuts.
    bed=model.beds[0]
    K=model.amplitude*model.normal[2]
    def values(points):
        x,y=((points[:,:2]-model.center)/model.width).T
        s=model.base.stratigraphic_coordinate(points)
        return s,np.array([s-K*(1+x),s-K*(1-x),s-K*(1+y),s-K*(1-y)])
    sa,fa=values(a); sb,fb=values(b)
    def interval(left,right,level,strict):
        slope=right-left
        t=np.divide(level-left,slope,out=np.zeros_like(left),where=slope!=0)
        lo=np.where(slope<0,np.clip(t,0,1),0.)
        hi=np.where(slope>0,np.clip(t,0,1),1.)
        hi=np.where((slope==0)&((left>=level) if strict else (left>level)),0.,hi)
        return lo,hi
    def cumulative(level,strict):
        l,h=interval(sa,sb,level,strict)
        lo,hi=interval(fa,fb,level,strict)
        left,right=lo.max(axis=0),hi.min(axis=0)
        return h-l+np.maximum(0,right-left)-np.maximum(0,np.minimum(right,h)-np.maximum(left,l))
    frac=cumulative(bed.offset_m+bed.thickness_m/2,False)-cumulative(bed.offset_m-bed.thickness_m/2,True)
    return np.clip(frac,0,1)*np.linalg.norm(b-a,axis=1)


def weak_lengths(model,grid):
    if isinstance(model,LocalUplift):
        measured=tent_integral(model,grid.a,grid.b)
        exact=tent_reference(model,grid.a,grid.b)
    else:
        b,=model.beds
        spec=dict(dip_deg=model.dip_deg,strike_deg=model.strike_deg,fold=None,faults=[vars(f) for f in model.faults],
                  layers=[dict(thickness_m=b.thickness_m,offset_m=b.offset_m,windows=[vars(w) for w in b.windows])])
        measured=evaluate(model,grid.a,grid.b,horizon_atol=HORIZON_ATOL)[0]
        exact=exact_edges(spec,model.anchor,grid.a,grid.b,horizon_atol=HORIZON_ATOL)[0]
    np.testing.assert_allclose(measured,exact,rtol=0,atol=1e-8)
    return measured,exact
