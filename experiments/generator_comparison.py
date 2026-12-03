"""Cross-generator quartets, physical reference scores and near-optimal corridors."""
import argparse
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from costfields.cost_model import CostField
from costfields.continuous_terms import certify_floor,noise_average
from costfields.folded_integration import integrate,support
from experiments.connectivity import grids
from experiments.uncertainty_propagation import signature
from experiments.geological_bias import quadrature_noise
from experiments.comparison_design import OUT,setup
from metrics.spatial_distances import Supports,jaccard,directed
from metrics.record import measure
from reference.horizon_graph import HeapRouter
from reference.folded_intersections import lengths

RULES=["M0","M1","R4","R5","Rref","pyKasso"]


def graph_matrix(grid,w):
    keep=np.isfinite(w)
    a,b=grid.left[keep],grid.right[keep]
    return csr_matrix((np.tile(w[keep],2),(np.r_[a,b],np.r_[b,a])),shape=(len(grid.xyz),)*2)


class GraphDistances:
    def __init__(self,g,w):
        self.csr=graph_matrix(g,w)
        self.tree=lru_cache(None)(self._tree)

    def _tree(self,i):
        return dijkstra(self.csr,indices=i,return_predecessors=True)

    def route(self,i,o):
        dist,pred=self.tree(o)
        if not np.isfinite(dist[i]):
            raise ValueError("Disconnected finite benchmark graph")
        line=[i]
        while line[-1]!=o:
            line.append(int(pred[line[-1]]))
        return np.array(line),float(dist[i])


def corridor(trees,ends,eps):
    dest=trees.tree(ends[-1])[0]
    return [[(trees.tree(i)[0]+dest <= (1+e)*dest[i]+1e-9) for e in eps] for i in ends[:-1]]


def physical(lines):
    a=np.concatenate([p[:-1] for p in lines])
    b=np.concatenate([p[1:] for p in lines])
    # Distances weight the union of unique, positive-length segments.
    rev=(a[:,0]>b[:,0])|((a[:,0]==b[:,0])&((a[:,1]>b[:,1])|((a[:,1]==b[:,1])&(a[:,2]>b[:,2]))))
    ab=np.unique(np.c_[np.where(rev[:,None],b,a),np.where(rev[:,None],a,b)],axis=0)
    ab=ab[np.any(ab[:,:3]!=ab[:,3:],axis=1)]
    a,b=ab[:,:3],ab[:,3:]
    le=np.linalg.norm(b-a,axis=1)
    n=np.ceil(le/5).astype(int)
    parent=np.repeat(np.arange(len(n)),n)
    t=(np.arange(len(parent))-np.repeat(np.cumsum(n)-n,n)+.5)/n[parent]
    return dict(a=a,b=b,points=a[parent]+t[:,None]*(b-a)[parent],weights=(le/n)[parent])


def run(out):
    cfg,geo,grid,models,labels,jobs=setup()
    p=geo["cost"]
    _,ref,order=grids(tuple(map(tuple,cfg["bounds_m"])),tuple(cfg["step_m"]),0,26)
    with gzip.open(out/"native_paths.json.gz","rt",encoding="utf8") as f:
        native={x["task"]:x for x in json.load(f)}
    expected={j["task"] for j in jobs}
    if set(native)!=expected or any(row["status"]!="ok" for row in native.values()):
        raise ValueError("Incomplete external panel; inspect native_paths.json.gz")
    # L1 contains no fault discount; certify the minimum of the actual L1 field.
    fields={s:CostField(models["S1_base"],p|{"seed":s,"fault_preference":0.}) for s in cfg["field_seeds"]}
    noise={}
    for s,field in fields.items():
        certify_floor(field,cfg["bounds_m"])
        ns=p["sigma"]*field.noise(grid.xyz)
        nr=p["sigma"]*quadrature_noise(field,ref,8)
        ng=p["sigma"]*noise_average(field,grid.a,grid.b)
        np.testing.assert_allclose(ng,nr[order],atol=1e-12)
        noise[s]=(ns,nr,ng)
    archived={}
    raw={}
    supp=Supports(grid,cfg["bounds_m"],35,[12.5]*3,5)
    @lru_cache(maxsize=750)
    def shape(key):
        return supp.describe([np.array(x) for x in archived[key]])
    @lru_cache(maxsize=750)
    def geom(key):
        return physical(raw[key] if key in raw else [grid.xyz[x] for x in archived[key]])
    @lru_cache(maxsize=4096)
    def displacement(a,b):
        if a==b:return 0.
        first,second=geom(a),geom(b)
        return max(directed(first,second),directed(second,first))
    results={};corr={};audits=[];base_reference={}
    for model,m in models.items():
        if model.endswith("_base"):
            base_reference.clear()
        group=[j for j in jobs if j["model"]==model]
        counts=dict(edge_queries=0,point_queries=0)
        w,gate,near=integrate(m,grid.a,grid.b,cfg,counts)
        extra=dict(edge_queries=0,point_queries=0)
        gate=support(m,grid.a,grid.b,w,gate,near,cfg,extra)
        exact,error=lengths(m,ref.a,ref.b,cfg["reference_fraction_tol"])
        maxdiff=abs(w-exact[order]).max()
        if np.any(abs(w-exact[order])>error[order]+1e-7):
            raise ValueError("Independent weak-length enclosure failed")
        audits.append(dict(model=model,nodes=len(grid.xyz),edges=len(w),max_error_m=maxdiff,
                           reference_bound_m=error.max(),prohibited_edges=((w==0)&~gate).sum(),**counts,
                           support_edge_queries=extra["edge_queries"],support_point_queries=extra["point_queries"]))
        for seed,field in fields.items():
            tasks={j["task"]:j["ends"] for j in group if j["field_seed"]==seed}
            ns,nr,ng=noise[seed]
            node=p["carbonate"]+(p["weak"]-p["carbonate"])*labels[model]+ns
            wr=ref.length*(p["carbonate"]+nr)+(p["weak"]-p["carbonate"])*exact
            wr4=grid.length*(p["carbonate"]+ng)+(p["weak"]-p["carbonate"])*w
            weights=dict(M0=grid.length,M1=grid.length*(node[grid.left]+node[grid.right])/2,R4=wr4,
                         R5=np.where((w==0)&~gate,np.inf,wr4),Rref=wr[order])
            checks=HeapRouter(ref,wr)
            if model.endswith("_base"):
                base_reference[m.name,seed]=(wr[order],checks)
            initial_weights,initial_router=base_reference[m.name,seed]
            all_trees={k:GraphDistances(grid,v) for k,v in weights.items()}
            for task,ends in tasks.items():
                external=native[task]
                for rule in RULES:
                    if rule=="pyKasso":
                        lines=[np.array(z) for z in external["paths"]]
                        masks=[[np.unpackbits(np.frombuffer(bytes.fromhex(v),dtype=np.uint8),count=len(grid.xyz)).astype(bool)
                                for v in per] for per in external["corridors"]]
                        path="native_"+task
                        raw[path]=[np.asarray(z) for z in external["raw"]]
                        cost=sum(external["travel_times"])
                        resources={k:external[k] for k in ("runtime","peak_memory")}
                    else:
                        router=checks if rule=="Rref" else all_trees[rule]
                        with measure() as resources:
                            solved=[router.route(i,ends[-1]) for i in ends[:-1]]
                        lines=[v[0] for v in solved]
                        cost=sum(v[1] for v in solved)
                        path=signature(lines)
                        masks=corridor(all_trees[rule],ends,cfg["near_optimal"])
                    archived[path]=[line.tolist() for line in lines]
                    refopt=sum(checks.route(i,ends[-1])[1] for i in ends[:-1])
                    ids=[grid.edge_ids(line) for line in lines]
                    refcost=sum(wr[order][ix].sum() for ix in ids)
                    original_cost=sum(initial_weights[ix].sum() for ix in ids)
                    original_opt=sum(initial_router.route(i,ends[-1])[1] for i in ends[:-1])
                    net=shape(path)
                    absraw=np.nan;rawcost=np.nan
                    if rule=="pyKasso":
                        absraw=0.;rawcost=0.
                        for line in raw[path]:
                            a,b=line[:-1],line[1:]
                            le=np.linalg.norm(b-a,axis=1)
                            wk,_=lengths(m,a,b,cfg["reference_fraction_tol"])
                            absraw+=le.sum()
                            rawcost+=np.sum(le*(p["carbonate"]+p["sigma"]*noise_average(field,a,b))+(p["weak"]-p["carbonate"])*wk)
                    if refcost<refopt-1e-7:
                        raise ValueError("Raster route below finite-graph reference optimum")
                    corr[task,rule]=[np.logical_or(x,y) for x,y in zip(*masks)]
                    results[task,rule]=dict(path_id=path,connected=True,path_cost=cost,network_length=net["length"],
                        weak_length=exact[order][net["ids"]].sum(),shared_fraction=net["shared"],reference_cost=refcost,
                        reference_optimum=refopt,graph_regret=refcost/refopt-1,raw_length_sum=absraw,
                        raw_reference_cost=rawcost,original_reference_cost=original_cost,
                        original_reference_optimum=original_opt,original_graph_regret=original_cost/original_opt-1,**resources)
        print(model,len(results),flush=True)
    records=[];nearrows=[]
    for j in jobs:
        base_tag=(j["geometry_id"],j["perturbation_id"],j["endpoint_id"],j["field_seed"])
        if j["configuration"]=="C00":
            base=j["task"]
            last=base_tag
        assert last==base_tag
        key={k:v for k,v in j.items() if k!="ends"}
        key.update(concept_id=j["model"],grid_id="50x50x50_p0_n26",inlet1=j["ends"][0],inlet2=j["ends"][1],outlet=j["ends"][2])
        for rule in RULES:
            row=results[j["task"],rule]
            path=row["path_id"];original=results[base,rule]["path_id"]
            refpath=results[j["task"],"Rref"]["path_id"]
            records.append(key|row|dict(routing_rule=rule,node_distance=jaccard(shape(original)["nodes"],shape(path)["nodes"]),
                        p90_m=displacement(original,path),p90_to_reference_m=displacement(refpath,path)))
            for idx,eps in enumerate(cfg["near_optimal"]):
                mask=corr[j["task"],rule][idx];gold=corr[j["task"],"Rref"][idx];old=corr[base,rule][idx]
                def overlap(x,y):
                    return (x&y).sum()/max(1,(x|y).sum())
                nearrows.append(key|dict(routing_rule=rule,epsilon=eps,eligible_nodes=mask.sum(),ref_nodes=gold.sum(),
                    reference_overlap=overlap(mask,gold),baseline_overlap=overlap(mask,old)))
    with TemporaryDirectory(dir=out) as directory:
        stage=Path(directory)
        for name,rows in [("records",records),("corridors",nearrows),("edge_audit",audits)]:
            pd.DataFrame(rows).to_csv(stage/(name+".csv"),index=False)
        with gzip.open(stage/"paths.json.gz","wt") as f:json.dump(archived,f,separators=(",",":"))
        keys=sorted(corr)
        np.savez_compressed(stage/"corridor_masks.npz",tasks=[t for t,_ in keys],rules=[r for _,r in keys],
                            shape=grid.shape,epsilons=cfg["near_optimal"],
                            masks=np.stack([np.packbits(corr[k],axis=-1) for k in keys]))
        for file in stage.iterdir():file.replace(out/file.name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
