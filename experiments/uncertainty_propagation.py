"""Frozen matched four-configuration experiment and elevation-feedback intervention."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
import psutil
from costfields.cost_model import CostField
from costfields.continuous_terms import certify_floor,elevation_average,fault_average,noise_average
from geology.synthetic_models import CONFIG,load_models
from geology.perturbations import change,interface_distance,weak_lengths,weak_nodes
from metrics.spatial_distances import Supports,distances,jaccard
from routing.lattice import Lattice

ROOT=CONFIG.parents[1]
DESIGN=ROOT/"configs/uncertainty_propagation.json"
OUT=ROOT/"results/uncertainty_propagation"
CONFIGURATIONS=[("C00",0,0),("C10",1,0),("C01",0,1),("C11",1,1)]


def peak_bytes(process):
    if sys.platform=="win32":
        return process.memory_info().peak_wset
    import resource
    size=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return size if sys.platform=="darwin" else size*1024


def mapped(grid,model,sites,cfg):
    return mapped_from_labels(grid,weak_nodes(model,grid.xyz),sites,cfg)


def mapped_from_labels(grid,weak,sites,cfg):
    ends=[]
    for point in sites:
        d=grid.xyz-point
        # Depth measured from a common synthetic surface datum.
        depth=cfg["surface_z_m"]-grid.xyz[:,2]
        target_depth=cfg["surface_z_m"]-point[2]
        ok=(np.hypot(d[:,0],d[:,1])<=cfg["horiz_search_radius_m"]) & (
            abs(depth-target_depth)<=cfg["depth_halfwindow_m"]) & ~weak
        ids=np.flatnonzero(ok)
        if not len(ids):
            raise ValueError(f"No carbonate candidate within the frozen search volume at {point}")
        ix=np.lexsort((ids,abs(d[ids,2]),(d[ids]**2).sum(axis=1)))
        ends.append(int(ids[ix[0]]))
    if len(set(ends))!=len(ends):
        raise ValueError("Mapped terminals coincide")
    return tuple(ends)


def signature(lines):
    payload=json.dumps([v.tolist() for v in lines],separators=(",",":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def experiment(cfg,geo,m,mode):
    step=cfg["core_step_m"] if mode=="core" else cfg["transfer_step_m"]
    grid=Lattice(cfg["bounds_m"],step)
    support=Supports(grid,cfg["bounds_m"],cfg["buffer_radius_m"],cfg["buffer_sample_step_m"],cfg["p90_step_m"])
    models={"base":m}; details={}
    for slot,kind in enumerate(cfg["components"][m.name]):
        for level,value in zip(("low","high"),cfg["levels"][kind]):
            code=f"{kind}_{level}"
            models[code]=change(m,kind,value,cfg)
            details[code]=(slot,kind,level)
    params=geo["cost"]
    seeds=cfg["seeds"] if mode=="core" else [cfg["transfer_seed"]]
    noise={}
    for s in seeds:
        field=CostField(m,params|{"seed":s})
        noise[s,"R0d"]=params["sigma"]*field.noise(grid.xyz)
        noise[s,"R4"]=params["sigma"]*noise_average(field,grid.a,grid.b)
    material={}; structural={}; true={}
    for name,model in models.items():
        measured,true[name]=weak_lengths(model,grid)
        labels=weak_nodes(model,grid.xyz).astype(float)
        material[name]={"R0d":labels,"R4":np.clip(measured/grid.length,0,1)}
        structural[name]={"R0d":0.,"R4":0.}
        if model.faults:
            d=model.faults[0].signed_distance(grid.xyz,model.anchor[2])
            structural[name]={"R0d":-params["fault_preference"]*np.exp(-abs(d)/params["fault_decay_m"]),
                              "R4":-params["fault_preference"]*fault_average(d[grid.left],d[grid.right],params["fault_decay_m"])}
    profiles={}; uniform={}; shape_cache={}; traces={}; distance_cache={}; rows=[]; mapping=[]; control=[]
    process=psutil.Process()

    def elevation(i,o,rule):
        if (i,o,rule) not in profiles:
            a,b=grid.xyz[[i,o]]
            if rule=="R0d":
                d=b-a
                t=np.clip(((grid.xyz[:,:2]-a[:2])@d[:2])/(d[:2]@d[:2]),0,1)
                height=abs(grid.xyz[:,2]-a[2]-t*d[2])
            else:
                height=elevation_average(grid.a,grid.b,a,b)
            profiles[i,o,rule]=params["elevation_penalty_per_m"]*height
        return profiles[i,o,rule]

    def uniform_length(ends):
        if ends not in uniform:
            edges=[grid.edge_ids(grid.route(grid.length,i,ends[-1])[0]) for i in ends[:-1]]
            uniform[ends]=grid.length[np.unique(np.concatenate(edges))].sum()
        return uniform[ends]

    def compare(first,second):
        if first==second:
            return (0.,0.,0.)
        pair=tuple(sorted([first,second]))
        if pair not in distance_cache:
            distance_cache[pair]=distances(shape_cache[pair[0]],shape_cache[pair[1]])
        return distance_cache[pair]

    for group,desc in cfg["groups"].items():
        if mode!="core" and group not in cfg["transfer_groups"]:
            continue
        sites=np.asarray(desc["sites"],float)
        terminals={name:mapped(grid,model,sites,cfg) for name,model in models.items()}
        base=terminals["base"]
        base_points=grid.xyz[list(base)]
        separation=interface_distance(m,base_points)
        for seed in seeds:
            for rule in cfg["rules"]:
                cache={}
                def network(name,ends,prefs):
                    key=(name,ends,prefs)
                    if key not in cache:
                        start=perf_counter()
                        lines=[]; costs=[]
                        frac=material[name][rule]
                        for i,pi in zip(ends[:-1],prefs[:-1]):
                            extra=noise[seed,rule]+structural[name][rule]+elevation(pi,prefs[-1],rule)
                            price=params["carbonate"]+frac*(params["weak"]-params["carbonate"])+extra
                            if rule=="R0d":
                                price=np.maximum(params["minimum"],price)
                                price=(price[grid.left]+price[grid.right])/2
                            route,cost=grid.route(grid.length*price,i,ends[-1])
                            if route is None:
                                raise ValueError("Unreachable terminal on the complete finite-cost graph")
                            lines.append(route);costs.append(cost)
                        path=signature(lines)
                        if path not in shape_cache:
                            shape_cache[path]=support.describe(lines)
                            traces[path]=[line.tolist() for line in lines]
                        geom=shape_cache[path]
                        ids=geom["ids"]
                        cache[key]=dict(path_id=path,connected=True,path_cost=sum(costs),network_length=geom["length"],
                           normalized_length=geom["length"]/uniform_length(ends),shared_fraction=geom["shared"],
                           weak_length=true[name][ids].sum(),baseline_weak_m=true["base"][ids].sum(),
                           runtime=perf_counter()-start,peak_memory=peak_bytes(process))
                    return cache[key]
                baseline=network("base",base,base)["path_id"]
                for code,(slot,kind,level) in details.items():
                    current=terminals[code]; points=grid.xyz[list(current)]
                    shifts=np.linalg.norm(points-base_points,axis=1)
                    if rule==cfg["rules"][0] and seed==seeds[0]:
                        for j,(q,b,c) in enumerate(zip(sites,base,current)):
                            mapping.append(dict(panel=mode,geometry_id=m.name,perturbation_id=code,endpoint_id=group,
                                site=j,site_xyz=q.tolist(),baseline_node=b,mapped_node=c,baseline_xyz=grid.xyz[b].tolist(),
                                mapped_xyz=grid.xyz[c].tolist(),movement_m=shifts[j],interface_separation_m=separation[j]))
                    model=models[code]
                    wc=model.beds[0].windows
                    cov=dict(moved=bool(shifts.max()>0),max_move_m=shifts.max(),min_interface_m=separation.min(),
                             thickness_m=model.beds[0].thickness_m,
                             window_rim_m=min(abs(wc[0].radial_distance(base_points)-wc[0].radius_m)) if wc else None)
                    for feedback in cfg["profiles"]:
                        for label,f,e in CONFIGURATIONS:
                            ends=current if e else base
                            prefs=ends if feedback=="updated" else base
                            rec=network(code if f else "base",ends,prefs)
                            node,buf,pdist=compare(baseline,rec["path_id"])
                            rows.append(dict(panel=mode,geometry_id=m.name,concept_id="as_defined",
                                perturbation_id=code,slot=slot,kind=kind,level=level,
                                grid_id="x".join(map(str,step)),endpoint_id=group,field_seed=seed,
                                routing_rule=rule,configuration=label,feedback=feedback,**rec,**cov,
                                occupied_distance=node,buffer_distance=buf,p90_m=pdist))
                        if feedback=="updated":
                            for label,f in [("C01",0),("C11",1)]:
                                name=code if f else "base"
                                frozen=network(name,current,base)
                                dynamic=network(name,current,current)
                                node,buf,dist=compare(frozen["path_id"],dynamic["path_id"])
                                control.append(dict(panel=mode,geometry_id=m.name,perturbation_id=code,endpoint_id=group,
                                   field_seed=seed,routing_rule=rule,configuration=label,moved=cov["moved"],
                                   max_move_m=cov["max_move_m"],path_changed=frozen["path_id"]!=dynamic["path_id"],
                                   occupied_distance=node,buffer_distance=buf,p90_m=dist,
                                   cost_change=dynamic["path_cost"]-frozen["path_cost"]))
    return rows,mapping,traces,control


def run(out):
    cfg=json.loads(DESIGN.read_text())
    geo,models=load_models()
    floors=[]
    for seed in cfg["seeds"]:
        field=CostField(models["S1"],geo["cost"]|{"seed":seed})
        floors.append(dict(field_seed=seed,domain_lower_bound=certify_floor(field,cfg["bounds_m"]),
                           clipping_floor=geo["cost"]["minimum"]))
    records=[]; maps=[]; paths={}; feedback=[]
    for name in cfg["components"]:
        for mode in ["core","transfer"]:
            rows,mapping,traces,checks=experiment(cfg,geo,models[name],mode)
            records.extend(rows); maps.extend(mapping); feedback.extend(checks)
            paths.setdefault(mode,{}).update(traces)
            print(name,mode,len(rows),len(traces),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)
        for filename,data in [("records",records),("terminals",maps),("feedback",feedback),("floor_bounds",floors)]:
            pd.DataFrame(data).to_csv(stage/(filename+".csv"),index=False)
        with gzip.open(stage/"paths.json.gz","wt",encoding="utf8") as stream:
            json.dump(paths,stream,separators=(",",":"))
        for file in stage.iterdir():
            file.replace(out/file.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
