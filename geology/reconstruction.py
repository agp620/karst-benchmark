"""Virtual observations, GemPy horizon reconstruction and observation-based window inference."""
from dataclasses import dataclass
from contextlib import redirect_stdout
import io

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import qmc


def true_heights(model,xy):
    n=model.normal
    mid=model.anchor[2]+(model.beds[0].offset_m-(xy-np.asarray(model.anchor[:2]))@n[:2])/n[2]
    half=model.beds[0].thickness_m/(2*n[2])
    return mid-half,mid+half


def observations(model,prior,cfg,layout,seed):
    bounds=np.asarray(prior["bounds_m"][:2],float)
    uv=qmc.Sobol(2,scramble=True,seed=seed).random_base2(4)
    if layout=="west":
        uv[:,0]*=cfg["west_fraction"]
    xy=bounds[:,0]+(bounds[:,1]-bounds[:,0])*uv
    rows=[]
    def put(source,site,rank,kind,x,y,z=np.nan,contact="",unit="",end=np.nan,normal=(np.nan,)*3):
        rows.append(dict(source=source,site=site,rank=rank,kind=kind,x=x,y=y,z=z,contact=contact,unit=unit,
                         end_z=end,nx=normal[0],ny=normal[1],nz=normal[2]))
    def attitude(source,site,rank,x,y,z,rng):
        n=model.normal
        # Independent angular noise along two tangent directions, also defined for horizontal bedding.
        tangent=np.cross(n,[0.,1.,0.])
        tangent/=np.linalg.norm(tangent)
        error=np.deg2rad(rng.normal(0,cfg["attitude_sd_deg"],2))
        perturbed=n+error[0]*tangent+error[1]*np.cross(n,tangent)
        put(source,site,rank,"attitude",x,y,z,contact="top",normal=perturbed/np.linalg.norm(perturbed))
    def log(source,j,point):
        x,y=point
        rank=j+1 if source=="hole" else 0
        ident=f"{source}{j+1:02}"
        rng=np.random.default_rng([seed,10 if source=="hole" else 20,j])
        low,high=cfg["log_z_m"]
        base,top=true_heights(model,np.asarray(point))
        present=bool(model.weak(np.array([[x,y,(base+top)/2]]))[0])
        if present:
            shift=rng.normal(0,cfg["collar_sd_m"])
            base,top=np.array([base,top])+shift+rng.normal(0,cfg["contact_sd_m"],2)
            if not low<base<top<high:
                raise ValueError("Unordered synthetic contacts")
            for name,z in [("base",base),("top",top)]:
                put(source,ident,rank,"contact",x,y,z,contact=name)
            intervals=[(low,base,"host"),(base,top,"weak"),(top,high,"host")]
            if j%4==0 or source=="section":
                attitude(source,ident,rank,x,y,top,rng)
        else:
            intervals=[(low,high,"host")]
        for z,end,unit in intervals:
            put(source,ident,rank,"interval",x,y,z,unit=unit,end=end)
    for j,point in enumerate(xy):
        log("hole",j,point)
    for j,x in enumerate(cfg["section_x_m"]):
        log("section",j,(x,cfg["section_y_m"]))
    # Two mapped exposures on inclined faces beyond the routing box.
    for j,x in enumerate(cfg["outcrop_x_m"]):
        y0=cfg["face_y0_m"]
        pair=true_heights(model,np.array([x,y0]))
        for k,(name,z0) in enumerate(zip(("base","top"),pair)):
            y=y0+(z0-cfg["face_z0_m"])/(cfg["face_slope"]+model.normal[1]/model.normal[2])
            z=cfg["face_z0_m"]+cfg["face_slope"]*(y-y0)
            rng=np.random.default_rng([seed,30,j,k])
            z+=rng.normal(0,cfg["contact_sd_m"])
            put("outcrop",f"face{j+1}",0,"contact",x,y,z,contact=name)
            if name=="top":
                attitude("outcrop",f"face{j+1}",0,x,y,z,rng)
    return pd.DataFrame(rows)


def fit_window(obs):
    """Recover a disk consistent with observed full-depth bed presence/absence."""
    log=obs[obs.kind=="interval"].groupby("site",sort=True)
    xy=log[["x","y"]].first().to_numpy()
    present=log.unit.apply(lambda x:(x=="weak").any()).to_numpy()
    if present.all():
        return None,0
    if not present.any():
        raise ValueError("Window unbracketed by any bed observation")
    missing,host=xy[~present],xy[present]
    origin=missing.mean(axis=0)
    # For every missing-present pair require |missing-c|^2 <= |present-c|^2.
    a=(missing-origin)/100
    b=(host-origin)/100
    coeff=(2*(b[None,:,:]-a[:,None,:])).reshape(-1,2)
    upper=((b*b).sum(1)[None,:]-(a*a).sum(1)[:,None]).ravel()
    opt=minimize(lambda c: c@c,np.zeros(2),jac=lambda c:2*c,
                 constraints=LinearConstraint(coeff,-np.inf,upper-1e-6),method="SLSQP",options={"ftol":1e-12})
    if not opt.success:
        raise ValueError(opt.message)
    center=origin+100*opt.x
    inner=np.linalg.norm(missing-center,axis=1).max()
    outer=np.linalg.norm(host-center,axis=1).min()
    radius=(inner+outer)/2
    assert (np.linalg.norm(xy-center,axis=1)<radius).tolist()==(~present).tolist()
    return (*center,radius),len(missing)


def fit_contacts(obs,axes,cfg):
    import gempy as gp
    p=obs[obs.kind=="contact"].sort_values("contact",ascending=False)
    o=obs[obs.kind=="attitude"]
    names={"top":1,"base":2}
    points=gp.data.SurfacePointsTable.from_arrays(*(p[v].to_numpy() for v in ["x","y","z"]),
                                                 names=p.contact.to_numpy(),name_id_map=names)
    attitudes=gp.data.OrientationsTable.from_arrays(*(o[v].to_numpy() for v in ["x","y","z","nx","ny","nz"]),
                                                   names=o.contact.to_numpy(),name_id_map=names)
    frame=gp.data.StructuralFrame.from_data_tables(points,attitudes)
    # Order the physical interfaces explicitly, independent of table grouping order.
    frame.structural_groups[0].elements.sort(key=lambda e: ["top","base"].index(e.name))
    start,stop,step=cfg["vertical_probe_m"]
    z=np.arange(start,stop+step,step,dtype=float)
    query=np.stack(np.meshgrid(*axes,z,indexing="ij"),axis=-1).reshape(-1,3)
    with redirect_stdout(io.StringIO()):
        gm=gp.create_geomodel(project_name="synthetic_contacts",extent=cfg["gempy_extent_m"],
                              resolution=[4,4,4],structural_frame=frame,refinement=1)
        gp.set_custom_grid(gm.grid,xyz_coord=query,reset=True)
        sol=gp.compute_model(gm,engine_config=gp.data.GemPyEngineConfig(dtype="float64"))
    group=sol.root_output.outputs[0]
    scalar=np.asarray(group.scalar_fields.exported_fields.scalar_field)[group.grid.custom_grid_slice].reshape(len(axes[0]),len(axes[1]),len(z))
    thresholds=np.asarray(sol.scalar_field_at_surface_points).reshape(-1)
    if len(thresholds)!=2 or not np.isfinite(scalar).all():
        raise ValueError("Expected two finite GemPy horizons")
    levels=[]
    multi=0
    for level in sorted(thresholds):
        crossing=(scalar[...,:-1]<=level)&(scalar[...,1:]>level)
        counts=crossing.sum(axis=-1)
        if (counts==0).any():
            raise ValueError(f"Missing vertical horizon in {np.sum(counts==0)} columns")
        multi+=np.count_nonzero(counts>1)
        # Select the crossing nearest the plane estimated only from this contact's observations.
        label="base" if not levels else "top"
        picks=p[p.contact==label]
        plane=np.linalg.lstsq(np.c_[picks.x,picks.y,np.ones(len(picks))],picks.z,rcond=None)[0]
        predictor=axes[0][:,None]*plane[0]+axes[1][None,:]*plane[1]+plane[2]
        k=np.argmin(np.where(crossing,abs(z[:-1]+step/2-predictor[...,None]),np.inf),axis=-1)
        left=np.take_along_axis(scalar,k[...,None],axis=-1)[...,0]
        right=np.take_along_axis(scalar,(k+1)[...,None],axis=-1)[...,0]
        levels.append(z[k]+step*(level-left)/(right-left))
    if np.any(levels[0]>=levels[1]):
        raise ValueError("Crossed reconstructed contacts")
    return *levels,int(multi)


@dataclass
class HorizonGrid:
    axes: tuple
    base: np.ndarray
    top: np.ndarray
    disk: tuple | None
    omitted: bool=False

    def cell(self,xy):
        pos=np.stack([(xy[...,j]-axis[0])/(axis[1]-axis[0]) for j,axis in enumerate(self.axes)],axis=-1)
        ij=np.clip(np.floor(pos).astype(int),0,np.array([len(v)-2 for v in self.axes]))
        return ij[...,0],ij[...,1],pos[...,0]-ij[...,0],pos[...,1]-ij[...,1]

    def horizons(self,xy):
        i,j,u,v=self.cell(xy)
        def height(h):
            return ((1-np.maximum(u,v))*h[i,j]+np.maximum(u-v,0)*h[i+1,j]+
                    np.maximum(v-u,0)*h[i,j+1]+np.minimum(u,v)*h[i+1,j+1])
        return height(self.base),height(self.top)

    def bed_present(self,xy):
        if self.omitted:
            return np.zeros(xy.shape[:-1],bool)
        if self.disk is None:
            return np.ones(xy.shape[:-1],bool)
        x,y,r=self.disk
        return (xy[...,0]-x)**2+(xy[...,1]-y)**2>=r*r

    def weak(self,xyz):
        base,top=self.horizons(xyz[...,:2])
        return self.bed_present(xyz[...,:2])&(xyz[...,2]>=base)&(xyz[...,2]<=top)
