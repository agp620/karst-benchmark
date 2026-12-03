"""Segment integration and optional support checks for the frozen folded/faulted model."""
import numpy as np
from costfields.planar_integration import evaluate
from geology.perturbations import HORIZON_ATOL
from geology.slab import window_interval


def folded(model,a,b,iters,counts):
    delta=b-a
    n=len(a)
    normal=model.normal
    x=a-np.asarray(model.anchor)
    angle=np.deg2rad(model.fold.azimuth_deg)
    wave=2*np.pi*np.array([np.sin(angle),np.cos(angle)])/model.fold.wavelength_m
    phase=x[:,:2]@wave
    omega=delta[:,:2]@wave
    if np.any(abs(omega)>=2*np.pi):
        raise ValueError("Partition edges spanning a full fold wavelength")
    level=x@normal
    slope=delta@normal
    amp=normal[2]*model.fold.amplitude_m
    cuts=[np.zeros(n),np.ones(n)]
    ratio=np.divide(slope,amp*omega,out=np.full(n,2.),where=omega!=0)
    turn=np.arccos(np.clip(ratio,-1,1))
    for angle in [turn,-turn]:
        travel=np.where(omega>0,(angle-phase)%(2*np.pi),-((phase-angle)%(2*np.pi)))
        t=np.divide(travel,omega,out=np.zeros(n),where=omega!=0)
        cuts.append(np.where(abs(ratio)<=1,np.clip(t,0,1),0.))
    gate=np.ones(n,bool)
    near=np.zeros(n,bool)
    fault_data=[]
    for f in model.faults:
        u=f.signed_distance(a,model.anchor[2]);v=f.signed_distance(b,model.anchor[2])
        counts["point_queries"]+=2*n
        cross=(u>=0)!=(v>=0)
        root=np.divide(u,u-v,out=np.zeros(n),where=cross)
        cuts.append(root)
        near|=cross
        fault_data.append((u,v,f.throw_m*normal[2]))
    for j,(u,v,throw) in enumerate(fault_data):
        ids=np.flatnonzero((u>=0)!=(v>=0))
        if not len(ids): continue
        t=u[ids]/(u[ids]-v[ids])
        pos=a[ids]+t[:,None]*delta[ids]
        s=level[ids]+slope[ids]*t-amp*np.sin(phase[ids]+omega[ids]*t)
        counts["point_queries"]+=len(ids)
        for k,(l,r,h) in enumerate(fault_data):
            if k!=j: s-=h*(l[ids]+t*(r[ids]-l[ids])>=0)
        for bed in model.beds:
            solid=np.ones(len(ids),bool)
            for w in bed.windows:
                solid&=w.radial_distance(pos)>=w.radius_m
            gate[ids]&=~(solid&((abs(s-bed.offset_m)<=bed.thickness_m/2)|(abs(s-throw-bed.offset_m)<=bed.thickness_m/2)))
    ts=np.sort(cuts,axis=0)
    k,i=np.nonzero(np.diff(ts,axis=0)>0)
    left,right=ts[k,i],ts[k+1,i]
    mid=(left+right)/2
    shift=np.zeros(len(i))
    for u,v,h in fault_data:
        shift+=h*(u[i]+mid*(v[i]-u[i])>=0)
    def scalar(idx,t):
        edge=i[idx]
        counts["point_queries"]+=len(edge)
        return level[edge]+slope[edge]*t-amp*np.sin(phase[edge]+omega[edge]*t)-shift[idx]
    idx=np.arange(len(i))
    sl,sr=scalar(idx,left),scalar(idx,right)
    increasing=sr>=sl
    length=np.linalg.norm(delta,axis=1)
    frac=np.zeros(n)
    for bed in model.beds:
        roots=[]
        for horizon in [bed.offset_m-bed.thickness_m/2,bed.offset_m+bed.thickness_m/2]:
            cross=np.flatnonzero((sl<horizon)!=(sr<horizon))
            l,r=left[cross].copy(),right[cross].copy()
            for _ in range(iters):
                m=(l+r)/2
                go_right=(scalar(cross,m)<horizon)==increasing[cross]
                l,r=np.where(go_right,m,l),np.where(go_right,r,m)
            roots.append((cross,(l+r)/2))
        splits=[left,right]
        for cross,root in roots:
            t=left.copy();t[cross]=root;splits.append(t)
        parts=np.sort(splits,axis=0)
        win=bed.windows[0] if bed.windows else None
        if win:
            wl,wr=window_interval(a,b,win.radius_m,(win.x_m,win.y_m))
        for start,end in zip(parts[:-1],parts[1:]):
            use=np.flatnonzero(end>start)
            inside=abs(scalar(use,(start[use]+end[use])/2)-bed.offset_m)<=bed.thickness_m/2
            use=use[inside]
            edge=i[use]
            amount=end[use]-start[use]
            if win:
                near[edge]=True
                amount-=np.maximum(0,np.minimum(end[use],wr[edge])-np.maximum(start[use],wl[edge]))
            frac+=np.bincount(edge,weights=np.maximum(0.,amount),minlength=n)
    return frac*length,gate,near


def integrate(model,a,b,cfg,counts):
    counts["edge_queries"]+=len(a)
    if model.fold:
        return folded(model,a,b,cfg["root_bisections"],counts)
    weak,gate=evaluate(model,a,b,counts=counts,horizon_atol=HORIZON_ATOL)
    near=np.zeros(len(a),bool)
    for fault in model.faults:
        near|=(fault.signed_distance(a,model.anchor[2])>=0)!=(fault.signed_distance(b,model.anchor[2])>=0)
        counts["point_queries"]+=2*len(a)
    for bed in model.beds:
        if bed.windows:
            u=model.stratigraphic_coordinate(a)-bed.offset_m;v=model.stratigraphic_coordinate(b)-bed.offset_m
            near|=(np.minimum(u,v)<bed.thickness_m/2)&(np.maximum(u,v)>-bed.thickness_m/2)
            counts["point_queries"]+=2*len(a)
    return weak,gate,near


def support(model,a,b,weak,gate,near,cfg,counts):
    from experiments.connectivity import offsets
    keep=gate.copy()
    ix=np.flatnonzero((weak==0)&gate&near)
    if len(ix):
        shift=cfg["probe_radius_m"]*offsets(b[ix]-a[ix])
        w,g,_=integrate(model,np.tile(a[ix],(4,1))+shift,np.tile(b[ix],(4,1))+shift,cfg,counts)
        keep[ix]=((w==0)&g).reshape(4,-1).all(axis=0)
    return keep
