"""Matched grid-phase, adjacency and contrast experiments on the frozen connectivity panel."""
import argparse
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from itertools import product
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from costfields.planar_integration import evaluate, prices
from geology.synthetic_models import CONFIG, Fault, Window, load_models
from metrics.record import measure
from reference.planar_paths import ReferenceGraph, exact_edges
from routing.lattice import Lattice

ROOT = CONFIG.parents[1]
DESIGN = ROOT/"configs/connectivity.json"
OUT = ROOT/"results/connectivity"
RULES = ["R0d","R3","R4","R5","Rref"]


def design(cfg):
    for case in cfg["cases"]:
        for step,phase,k in product(cfg["steps_m"],cfg["phases"],cfg["neighbors"]):
            yield case,step,phase,k
        extra=cfg["matched_neighbors"]
        if case["name"] in extra["cases"]:
            for step,phase,k in product(cfg["steps_m"],cfg["phases"],extra["neighbors"]):
                yield case,step,phase,k
        extra=cfg["critical"]
        if case["name"] in extra["cases"]:
            for phase,k in product(extra["phases"],extra["neighbors"]):
                yield case,extra["step_m"],phase,k


def axes_for(bounds,steps,phase):
    # Boundary planes and the physical corner terminals remain fixed.
    axes=[]
    for (lo,hi),step in zip(bounds,steps):
        raw=np.arange(lo+phase*step,hi,step)
        axes.append(np.r_[lo,raw[(raw>lo)&(raw<hi)],hi])
    return axes


def geology(case,cfg,models,specs):
    model=models[case["model"]]
    spec=deepcopy(specs[case["model"]])
    windows=()
    if case.get("r"):
        windows=(Window(*cfg["window_center_m"],case["r"]),)
    faults=()
    if case.get("throw"):
        faults=(Fault(cfg["fault_at_x_m"],cfg["fault_dip_deg"],case["throw"]),)
    bed=replace(model.beds[0],thickness_m=case["h"],windows=windows)
    m=replace(model,beds=(bed,),dip_deg=case.get("dip",0),strike_deg=case.get("strike",0),faults=faults)
    spec.update(dip_deg=m.dip_deg,strike_deg=m.strike_deg,faults=[vars(f) for f in faults])
    spec["layers"]=[dict(offset_m=bed.offset_m,thickness_m=bed.thickness_m,windows=[vars(w) for w in windows])]
    return m,spec


class IndependentGrid(ReferenceGraph):
    """Enumerate integer index neighbours independently on nonuniform boundary cells."""
    def __init__(self,axes,neighbors):
        coords=list(product(*[range(len(a)) for a in axes]))
        index={q:i for i,q in enumerate(coords)}
        self.xyz=np.array(list(product(*axes)))
        self.index={tuple(p):i for i,p in enumerate(self.xyz)}
        offsets=[d for d in product((-1,0,1),repeat=3) if 0<sum(abs(k) for k in d)<={6:1,18:2,26:3}[neighbors]]
        edges=[]
        for i,(x,y,z) in enumerate(coords):
            for dx,dy,dz in offsets:
                j=index.get((x+dx,y+dy,z+dz))
                if j is not None and j>i:
                    edges.append((i,j))
        self.edges=np.array(edges)
        self.a,self.b=self.xyz[self.edges.T]
        self.length=np.linalg.norm(self.b-self.a,axis=1)


@lru_cache(maxsize=64)
def grids(bounds,step,phase,k):
    axes=axes_for(bounds,step,phase)
    grid=Lattice.from_axes(axes,k)
    ref=IndependentGrid(axes,k)
    lookup={tuple(e):i for i,e in enumerate(ref.edges)}
    order=np.array([lookup[(i,j)] for i,j in zip(grid.left,grid.right)])
    assert len(np.unique(order))==len(ref.edges)==len(grid.left)
    np.testing.assert_array_equal(grid.xyz,ref.xyz)
    return grid,ref,order


def offsets(delta):
    unit=delta/np.linalg.norm(delta,axis=1)[:,None]
    normal=np.cross(unit,np.eye(3)[abs(unit).argmin(axis=1)])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    other=np.cross(unit,normal)
    return np.concatenate([normal,-normal,other,-other])


def support(model,grid,weak,permit,radius,n,counts):
    """Four offset lines on zero-weak edges passing a window or crossing a fault."""
    if radius==0:
        return permit
    fresh=permit.copy()
    select=np.zeros(len(weak),bool)
    if model.faults:
        f=model.faults[0]
        select |= (f.signed_distance(grid.a,model.anchor[2])>=0)!=(f.signed_distance(grid.b,model.anchor[2])>=0)
        counts["point_queries"]+=2*len(select)
    if model.beds[0].windows:
        # For the combined cases this prefilter can include a fault jump; its
        # positive-width eligibility is also checked by the fault branch.
        sa=model.stratigraphic_coordinate(grid.a)
        sb=model.stratigraphic_coordinate(grid.b)
        half=model.beds[0].thickness_m/2
        select |= (np.minimum(sa,sb)<half)&(np.maximum(sa,sb)>-half)
        counts["point_queries"]+=2*len(select)
    ids=np.flatnonzero(select & (weak==0) & permit)
    if len(ids):
        shift=radius*offsets(grid.b[ids]-grid.a[ids])
        a=np.tile(grid.a[ids],(4,1))+shift
        b=np.tile(grid.b[ids],(4,1))+shift
        parts,g=evaluate(model,a,b,n,counts=counts)
        counts["edge_queries"]+=len(a)
        fresh[ids]=((parts==0)&g).reshape(4,-1).all(axis=0)
    return fresh


def geometry_price(rule,m,spec,grid,ref,cfg):
    E=len(grid.length)
    counts=dict(point_queries=0,edge_queries=0)
    permit=np.ones(E,bool)
    if rule=="R0d":
        nodes=m.weak(grid.xyz).astype(float)
        weak=grid.length*.5*(nodes[grid.left]+nodes[grid.right])
        counts["point_queries"]=len(nodes)
    elif rule=="R3":
        t=(np.arange(cfg["midpoints"])+.5)/cfg["midpoints"]
        xyz=grid.a[:,None,:]+(grid.b-grid.a)[:,None,:]*t[None,:,None]
        weak=m.weak(xyz).mean(axis=1)*grid.length
        counts.update(point_queries=E*len(t),edge_queries=E)
    elif rule=="Rref":
        weak,permit=exact_edges(spec,m.anchor,ref.a,ref.b)
        counts["edge_queries"]=E
    else:
        weak,permit=evaluate(m,grid.a,grid.b,cfg["subintervals"],counts=counts)
        counts["edge_queries"]=E
        if rule=="R5":
            permit=support(m,grid,weak,permit,cfg["support_m"],cfg["subintervals"],counts)
    return weak,permit,counts


def directed_distance(a,b,spacing):
    delta=np.diff(a,axis=0)
    length=np.linalg.norm(delta,axis=1)
    n=np.ceil(length/spacing).astype(int)
    e=np.repeat(np.arange(len(n)),n)
    fraction=(np.arange(len(e))-np.repeat(np.cumsum(n)-n,n)+.5)/n[e]
    samples=a[e]+fraction[:,None]*delta[e]
    ab=np.diff(b,axis=0)
    r=samples[:,None,:]-b[:-1]
    t=np.clip((r*ab).sum(axis=2)/(ab*ab).sum(axis=1),0,1)
    distance=np.linalg.norm(r-t[:,:,None]*ab,axis=2).min(axis=1)
    order=np.argsort(distance)
    weights=(length/n)[e][order]
    return distance[order[np.searchsorted(weights.cumsum(),.90*weights.sum())]]


def p90(a,b,spacing):
    if np.array_equal(a,b):
        return 0.
    return max(directed_distance(a,b,spacing),directed_distance(b,a,spacing))


def terminals(grid,faulted):
    lo,hi=grid.xyz.min(axis=0),grid.xyz.max(axis=0)
    if faulted:
        lo[2],hi[2]=hi[2],lo[2]
    return np.flatnonzero((grid.xyz==lo).all(1)).item(),np.flatnonzero((grid.xyz==hi).all(1)).item()


def timed(fn,repeats):
    times=[]
    for _ in range(repeats):
        start=perf_counter()
        result=fn()
        times.append(perf_counter()-start)
    return result,float(np.median(times))


def panel(case,step,phase,k,cfg,models,specs):
    grid,ref,order=grids(tuple(map(tuple,cfg["bounds_m"])),tuple(step),phase,k)
    m,spec=geology(case,cfg,models,specs)
    E=len(order)
    src,dst=terminals(grid,bool(m.faults))
    repeats=cfg["timing_repeats"]
    common=dict(case=case["name"],geometry_id=case["model"],concept_id="as_defined",configuration="C00",
                field_seed=0,phase=phase,neighbors=k,dx=step[0],dz=step[2],h=case["h"],dip=m.dip_deg,
                strike=m.strike_deg,pi_h=case["h"]/step[2],pi_a=step[0]/step[2],
                pi_f=case.get("throw",0)/case["h"],pi_w=case.get("r",0)/step[0],
                grid_id=f"{step[0]}x{step[2]}_p{phase}_n{k}",nodes=len(grid.xyz),edges=E,
                endpoint_id="descending" if m.faults else "ascending")
    rows=[]; bins=[]; sensitivity=[]; routes={}; edge_rows=[]
    for rule in ["Rref",*RULES[:-1]]:
        with measure() as memory:
            (weak,admit,counts),prep=timed(lambda:geometry_price(rule,m,spec,grid,ref,cfg),repeats)
            if rule=="Rref":
                refweak=weak[order]
                refpermit=admit[order]
            weak_ordered=refweak if rule=="Rref" else weak
            if rule in ("R4","R5"):
                np.testing.assert_allclose(weak,refweak,rtol=0,atol=1e-8)
            exact_open=(refweak==0)&refpermit
            allows=admit[order] if rule=="Rref" else admit
            predicted_open=(weak_ordered==0)
            if rule in ("R5","Rref"):
                predicted_open &= allows
            if rule=="R0d" and m.name in ("S1","S2"):
                pie=abs((grid.b-grid.a)@m.normal)/case["h"]
                missed=(refweak>1e-8)&(weak==0)
                assert (pie[missed]>1).all(),"Strictly exterior endpoints cannot skip a whole planar layer for Pi_e <= 1"
                for left,right in [(0,1),(1,2),(2,4),(4,np.inf)]:
                    mask=(pie<=right)&((pie>left) if left else True)
                    bins.append(common|dict(pi_e_lower=left,pi_e_upper=right,total=mask.sum(),
                                           exact_weak=((refweak>1e-8)&mask).sum(),missed=(missed&mask).sum()))
            edge_rows.append(common|dict(routing_rule=rule,max_edge_error_m=abs(weak_ordered-refweak).max(),
                              unpriced_edges=((weak_ordered==0)&(refweak>1e-8)).sum(),
                              priced_edges=(refweak>1e-8).sum(),ref_open_edges=exact_open.sum(),
                              false_open_edges=(predicted_open&~exact_open).sum(),
                              missed_open_edges=(~predicted_open&exact_open).sum()))
            pending=[]
            for ratio in cfg["contrasts"]:
                seal=ratio=="sealed"
                cw=np.inf if seal else float(ratio)
                def search():
                    if rule=="Rref":
                        ref.weak,ref.permit=weak,admit
                        ids,val=ref.solve(ref.costs(1.,cw,True),grid.xyz[src],grid.xyz[dst])
                    else:
                        ids,val=grid.route(prices(grid.length,weak,admit,1.,cw,rule=="R5"),src,dst)
                    return ids,val
                (path,value),solve=timed(search,repeats)
                ids=None if path is None else np.asarray(path)
                if rule=="Rref":
                    routes[ratio]=(ids,value)
                rid,opt=routes[ratio]
                connected=ids is not None
                conref=rid is not None
                exact_len=length=weak_error=rel=dist=loss=None
                invalid=False
                if connected:
                    ix=grid.edge_ids(ids)
                    length=float(grid.length[ix].sum())
                    exact_len=float(refweak[ix].sum())
                    weak_error=float(weak_ordered[ix].sum()-exact_len)
                    invalid=bool(((~refpermit[ix])&(refweak[ix]==0)).any() or (seal and exact_len>0))
                    if conref:
                        rel=(value/opt-1)
                        dist=p90(grid.xyz[ids],grid.xyz[rid],cfg["p90_step_m"])
                        if not invalid:
                            audited=length if seal else length+(cw-1)*exact_len
                            loss=audited/opt-1
                            assert loss>=-1e-9
                pending.append(common|dict(perturbation_id=f"{case['name']}_c{ratio}",routing_rule=rule,
                    pi_c=cw,sealed=seal,connected=connected,reference_connected=conref,
                    continuous_connected=(not seal or case.get("r",0)>0 or case.get("throw",0)>case["h"]),
                    path_cost=value if connected else None,network_length=length,weak_length=exact_len,
                    reference_cost=opt if conref else None,weak_length_error_m=weak_error,relative_cost_error=rel,
                    path_sha256=sha256(ids.astype("<i8").tobytes()).hexdigest() if connected else None,
                    audited_excess=loss,reference_invalid_path=invalid,p90_m=dist,
                    geometry_s=prep,search_s=solve,runtime=prep+solve,**counts))
        rows.extend(r|dict(peak_memory=memory["peak_memory"]) for r in pending)
        if rule=="R4" and case["name"] in cfg["sensitivity_cases"]:
            for width in cfg["support_sensitivity_m"]:
                permit=support(m,grid,weak,admit,width,cfg["subintervals"],dict(edge_queries=0,point_queries=0))
                path,_=grid.route(prices(grid.length,weak,permit,1.,np.inf,True),src,dst)
                sensitivity.append(common|dict(support_m=width,connected=path is not None,
                                              reference_connected=routes["sealed"][0] is not None,
                                              blocked_extra=((weak==0)&admit&~permit).sum()))
    return rows,bins,sensitivity,edge_rows


def run(out):
    cfg=json.loads(DESIGN.read_text())
    geocfg,models=load_models()
    combined=[[] for _ in range(4)]
    for case,step,phase,k in design(cfg):
        for dest,items in zip(combined,panel(case,step,phase,k,cfg,models,geocfg["models"])):
            dest.extend(items)
    names=["records","edge_span_bins","clearance_sensitivity","edges"]
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        for name,items in zip(names,combined):
            pd.DataFrame(items).to_csv(Path(temp)/(name+".csv"),index=False)
        for name in names:
            (Path(temp)/(name+".csv")).replace(out/(name+".csv"))
    print(f"{len(combined[0])} method/cost records across {len(combined[3])//len(RULES)} matched designs.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
