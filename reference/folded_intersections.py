"""Independent adaptive length enclosure for sinusoidal layers truncated by faults and disks."""
import numpy as np
from geology.perturbations import HORIZON_ATOL
from reference.planar_paths import exact_edges


def lengths(model,a,b,tol,counts=None):
    if counts is not None:
        counts["edge_queries"]+=len(a)
    spec={"layers":[dict(offset_m=x.offset_m,thickness_m=x.thickness_m,windows=[vars(w) for w in x.windows]) for x in model.beds],
          "faults":[vars(f) for f in model.faults],"fold":None,"dip_deg":model.dip_deg,"strike_deg":model.strike_deg}
    if not model.fold:
        return exact_edges(spec,model.anchor,a,b,horizon_atol=HORIZON_ATOL)[0],np.zeros(len(a))
    delta=b-a
    scale=np.linalg.norm(delta,axis=1)
    answer=np.zeros(len(a));bound=np.zeros(len(a))
    # Work in elevation, projecting the dipping planar contacts to z(x,y).
    dip,strike=np.deg2rad([model.dip_deg,model.strike_deg])
    horiz=np.tan(dip)*np.array([np.cos(strike),-np.sin(strike)])
    pos=a-np.asarray(model.anchor)
    base=pos[:,2]+pos[:,:2]@horiz
    rise=delta[:,2]+delta[:,:2]@horiz
    angle=np.deg2rad(model.fold.azimuth_deg)
    k=2*np.pi/model.fold.wavelength_m*np.array([np.sin(angle),np.cos(angle)])
    phi=pos[:,:2]@k;omega=delta[:,:2]@k
    amp=model.fold.amplitude_m
    fault_cuts=[np.zeros(len(a)),np.ones(len(a))]
    sides=[]
    for f in model.faults:
        cot=1/np.tan(np.deg2rad(f.dip_deg))
        u=a[:,0]-f.x_m+(a[:,2]-model.anchor[2])*cot
        v=delta[:,0]+delta[:,2]*cot
        sides.append((u,v,f.throw_m))
        fault_cuts.append(np.clip(np.divide(-u,v,out=np.zeros(len(a)),where=v!=0),0,1))
    for bed in model.beds:
        cuts=list(fault_cuts)
        for w in bed.windows:
            vec=np.array([w.x_m,w.y_m])-a[:,:2]
            speed=(delta[:,:2]**2).sum(1)
            closest=np.divide((vec*delta[:,:2]).sum(1),speed,out=np.zeros(len(a)),where=speed!=0)
            disc=w.radius_m**2-((vec-closest[:,None]*delta[:,:2])**2).sum(1)
            arm=np.sqrt(np.divide(np.maximum(disc,0),speed,out=np.zeros(len(a)),where=speed!=0))
            for t in (closest-arm,closest+arm):
                cuts.append(np.where(disc>0,np.clip(t,0,1),0.))
        ts=np.sort(cuts,axis=0)
        j,i=np.nonzero(np.diff(ts,axis=0)>0)
        l,r=ts[j,i],ts[j+1,i]
        mid=(l+r)/2
        solid=np.ones(len(i),bool)
        for w in bed.windows:
            xy=a[i,:2]+mid[:,None]*delta[i,:2]-[w.x_m,w.y_m]
            solid&=(xy*xy).sum(1)>=w.radius_m**2
        i,l,r,mid=(v[solid] for v in (i,l,r,mid))
        step=sum((h*(u[i]+mid*v[i]>=0) for u,v,h in sides),start=np.zeros(len(i)))
        low,high=(bed.offset_m+np.array([-.5,.5])*bed.thickness_m)/np.cos(dip)
        while len(i):
            if counts is not None:
                counts["point_queries"]+=2*len(i)
            yl=base[i]+rise[i]*l-amp*np.sin(phi[i]+omega[i]*l)-step
            yr=base[i]+rise[i]*r-amp*np.sin(phi[i]+omega[i]*r)-step
            # The deviation from the linear chord cannot exceed max|z''|*(r-l)^2/8.
            error=abs(amp)*(omega[i]*(r-l))**2/8
            mn,mx=np.minimum(yl,yr)-error,np.maximum(yl,yr)+error
            inside=(mn>=low)&(mx<=high)
            outside=(mn>high)|(mx<low)
            pending=~(inside|outside)
            small=pending & ((r-l)<=tol)
            answer+=np.bincount(i,weights=(r-l)*(inside+.5*small),minlength=len(a))
            bound+=np.bincount(i,weights=(r-l)*.5*small,minlength=len(a))
            select=pending & ~small
            i,l,r,step=(v[select] for v in (i,l,r,step))
            middle=(l+r)/2
            l,r=np.r_[l,middle],np.r_[middle,r]
            i,step=np.tile(i,2),np.tile(step,2)
    return answer*scale,bound*scale
