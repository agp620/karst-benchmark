"""Cold edge pricing and full-domain search on a balanced matched timing panel."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from costfields.cost_model import CostField
from costfields.continuous_terms import noise_average
from costfields.folded_integration import integrate,support
from experiments.connectivity import grids
from experiments.geological_bias import quadrature_noise
from experiments.generator_comparison import GraphDistances
from experiments.comparison_design import OUT,setup
from geology.perturbations import weak_nodes
from metrics.record import measure
from reference.horizon_graph import HeapRouter
from reference.folded_intersections import lengths

METHODS=["M0","M1","R4-full","R4-screen","R5","Rref"]


def screened(grid,ends,lower,first,price):
    """Exact union of per-inlet lower-bound screens; share already evaluated incumbent edges."""
    starts=GraphDistances(grid,first)
    baseline=[starts.route(i,ends[-1])[0] for i in ends[:-1]]
    ix=[grid.edge_ids(line) for line in baseline]
    incumbent_edges=np.unique(np.concatenate(ix))
    exact=np.full(len(lower),np.inf)
    exact[incumbent_edges]=price(incumbent_edges)
    upper=[exact[e].sum() for e in ix]
    relaxed=GraphDistances(grid,lower)
    dest=relaxed.tree(ends[-1])[0]
    retained=np.zeros(len(lower),bool)
    for i,u in zip(ends[:-1],upper):
        src=relaxed.tree(i)[0]
        via=lower+np.minimum(src[grid.left]+dest[grid.right],src[grid.right]+dest[grid.left])
        retained|=via<=u+1e-10*max(1,u)
    retained[incumbent_edges]=True
    pending=np.flatnonzero(retained&~np.isfinite(exact))
    exact[pending]=price(pending)
    return exact,1-retained.mean(),min(upper)


def timing(rule,m,grid,ref,order,ends,p,seed,cfg):
    counts=dict(edge_queries=0,point_queries=0)
    pruned=0.
    with measure() as stats:
        if rule!="M0":
            field=CostField(m,p|{"seed":seed})
        if rule=="M0":
            weights=grid.length
        if rule in ("M1","R4-screen"):
            weak=weak_nodes(m,grid.xyz) if len(m.beds)==1 and not m.fold else m.weak(grid.xyz)
            counts["point_queries"]+=len(weak)
            unit=p["carbonate"]+(p["weak"]-p["carbonate"])*weak+p["sigma"]*field.noise(grid.xyz)
            weights=grid.length*(unit[grid.left]+unit[grid.right])/2
        if rule in ("R4-full","R4-screen","R5"):
            lower=grid.length*(p["carbonate"]+p["sigma"]*noise_average(field,grid.a,grid.b))
            contrast=p["weak"]-p["carbonate"]
            def price(ix):
                return lower[ix]+contrast*integrate(m,grid.a[ix],grid.b[ix],cfg,counts)[0]
            if rule=="R4-screen":
                weights,pruned,_=screened(grid,ends,lower,weights,price)
            else:
                w,g,near=integrate(m,grid.a,grid.b,cfg,counts)
                weights=lower+contrast*w
                if rule=="R5":
                    keep=support(m,grid.a,grid.b,w,g,near,cfg,counts)
                    weights=np.where((w==0)&~keep,np.inf,weights)
        if rule=="Rref":
            weak,_=lengths(m,ref.a,ref.b,cfg["reference_fraction_tol"],counts)
            weights=ref.length*(p["carbonate"]+p["sigma"]*quadrature_noise(field,ref,8))+(p["weak"]-p["carbonate"])*weak
            engine=HeapRouter(ref,weights)
        else:
            engine=GraphDistances(grid,weights)
        solved=[engine.route(i,ends[-1]) for i in ends[:-1]]
    return solved,stats|counts|dict(pruning_ratio=pruned)


def run(out):
    cfg,geo,grid,models,_,jobs=setup()
    _,ref,order=grids(tuple(map(tuple,cfg["bounds_m"])),tuple(cfg["step_m"]),0,26)
    p=geo["cost"]
    seed=cfg["field_seeds"][0]
    external=pd.read_csv(out/"records.csv").query("routing_rule=='pyKasso' and field_seed==@seed and configuration=='C00' and perturbation_id=='shift'").set_index(["geometry_id","endpoint_id"])
    rows=[]
    native_timing=pd.read_csv(out/"native_timing.csv").set_index(["geometry_id","endpoint_id"]).sort_index()
    for j in jobs:
        if j["field_seed"]!=seed or j["configuration"]!="C00" or j["perturbation_id"]!="shift" or j["endpoint_id"] not in cfg["efficiency_groups"]:
            continue
        m=models[j["model"]]
        key=dict(geometry_id=m.name,endpoint_id=j["endpoint_id"],field_seed=seed)
        w,_=lengths(m,ref.a,ref.b,cfg["reference_fraction_tol"])
        common=(ref.length*(p["carbonate"]+p["sigma"]*quadrature_noise(CostField(m,p|{"seed":seed}),ref,8))+(p["weak"]-p["carbonate"])*w)
        oracle=HeapRouter(ref,common)
        optimum=sum(oracle.route(i,j["ends"][-1])[1] for i in j["ends"][:-1])
        for rep in range(cfg["efficiency_repeats"]):
            for rule in METHODS[rep:]+METHODS[:rep]:
                pair,record=timing(rule,m,grid,ref,order,j["ends"],p,seed,cfg)
                value=sum(c for _,c in pair)
                score=sum(common[order][grid.edge_ids(path)].sum() for path,_ in pair)
                rows.append(key|dict(rule=rule,repeat=rep,own_cost=value,reference_score=score,
                         reference_optimum=optimum,regret=score/optimum-1,edges=len(grid.length))|record)
        ext=external.loc[(m.name,j["endpoint_id"])]
        for measured in native_timing.loc[(m.name,j["endpoint_id"])].itertuples():
            assert ext.task==measured.task
            rows.append(key|dict(rule="pyKasso",repeat=measured.repeat,own_cost=ext.path_cost,reference_score=ext.reference_cost,
                                 reference_optimum=optimum,regret=ext.graph_regret,edges=len(grid.length),
                                 runtime=measured.runtime,peak_memory=measured.peak_memory))
    table=pd.DataFrame(rows)
    group=["geometry_id","endpoint_id","repeat"]
    shared=table[table.rule.isin(["R4-screen","R4-full"])].pivot(index=group,columns="rule",values="own_cost")
    np.testing.assert_allclose(shared["R4-full"],shared["R4-screen"],rtol=1e-11,atol=1e-8)
    assert table.query("rule in ['R4-full','R4-screen','Rref']").regret.abs().max()<1e-8
    t=table.groupby(["geometry_id","endpoint_id","rule"]).runtime.median().unstack()
    ratios=(t["R4-full"]/t["R4-screen"]).rename("screen_speedup").reset_index()
    table.merge(ratios,on=["geometry_id","endpoint_id"]).to_csv(out/"routing_performance.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
