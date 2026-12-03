"""Paired dominance, symmetric attribution, nested finite-design variance and cross-grid controls."""
import argparse
import gzip
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from analysis.variance import components
from experiments.uncertainty_propagation import DESIGN,OUT
from metrics.spatial_distances import Supports,jaccard,directed
from routing.lattice import Lattice

KEY=["panel","geometry_id","perturbation_id","endpoint_id","field_seed","routing_rule","feedback"]
SPATIAL=["occupied_distance","buffer_distance","p90_m"]
METRICS=SPATIAL+["path_cost","normalized_length","weak_length","baseline_weak_m","shared_fraction","connected"]


def decompose(records,tol):
    key=KEY+["slot","kind","level","moved","max_move_m","min_interface_m","thickness_m","window_rim_m"]
    if records.duplicated(KEY+["configuration"]).any():
        raise ValueError("Repeated configuration")
    long=records.melt(id_vars=key+["configuration"],value_vars=METRICS,var_name="metric")
    wide=long.set_index(KEY+["metric","configuration"]).value.unstack().astype(float)
    assert wide.notna().all().all() and list(wide.columns)==["C00","C01","C10","C11"]
    wide["field"]=wide.C10-wide.C00
    wide["mapping"]=wide.C01-wide.C00
    wide["joint"]=wide.C11-wide.C00
    wide["interaction"]=wide.joint-wide.field-wide.mapping
    wide["symmetric_field"]=wide.field+wide.interaction/2
    wide["symmetric_mapping"]=wide.mapping+wide.interaction/2
    np.testing.assert_allclose(wide.symmetric_field+wide.symmetric_mapping,wide.joint,atol=1e-10)
    wide=wide.reset_index().merge(records[key].drop_duplicates(),on=KEY,validate="many_to_one")
    wide["D_FE"]=wide.field-wide.mapping
    spatial=wide.metric.isin(SPATIAL)
    wide["dominance"]=np.where(~spatial,"",np.where(wide.D_FE>tol,"field",np.where(wide.D_FE<-tol,"mapping","tie")))
    return wide


def conditions(core):
    spatial=core[core.metric.isin(SPATIAL)].copy()
    spatial["interface_band"]=pd.cut(spatial.min_interface_m,[-np.inf,12.5,37.5,np.inf],
                                     labels=["<=12.5","12.5-37.5",">37.5"]).astype(str)
    spatial["move_band"]=pd.cut(spatial.max_move_m,[-1,0,25,50,np.inf],labels=["0","(0,25]","(25,50]",">50"]).astype(str)
    spatial["rim_band"]=np.where(spatial.window_rim_m.isna(),"",np.where(spatial.window_rim_m<=50,"<=50",">50"))
    rows=[]
    for column in ["all","geometry_id","kind","level","endpoint_id","moved","move_band","interface_band","thickness_m","rim_band"]:
        t=spatial.assign(all="all") if column=="all" else spatial
        for (rule,feedback,metric,group),g in t.groupby(["routing_rule","feedback","metric",column]):
            if group=="":continue
            counts=g.dominance.value_counts()
            rows.append(dict(routing_rule=rule,feedback=feedback,metric=metric,condition=column,group=group,n=len(g),
                             field_larger=counts.get("field",0),mapping_larger=counts.get("mapping",0),ties=counts.get("tie",0),
                             median_field=g.field.median(),median_mapping=g.mapping.median(),median_D_FE=g.D_FE.median(),
                             mean_interaction=g.interaction.mean(),mean_abs_interaction=g.interaction.abs().mean()))
    return pd.DataFrame(rows)


def variance(core):
    rows=[]; nested=[]
    dims=["kind","level","endpoint_id","field_seed"]
    for (rule,profile,metric),panel in core.groupby(["routing_rule","feedback","metric"]):
        total=float(panel.joint.var(ddof=0))
        means=panel.groupby("geometry_id").joint.mean()
        between=float(means.var(ddof=0)); within=0.
        for model,g in panel.groupby("geometry_id"):
            series=g.set_index(dims).joint.sort_index()
            assert len(series)==144 and not series.index.has_duplicates
            cube=series.to_numpy().reshape(4,2,6,3)
            var=float(cube.var())
            terms=components(cube,dims)
            within+=var/4
            factors=[("component","+".join(names),v) for names,v in terms.items()]
            for dim in dims:
                factors.extend([("first",dim,terms[(dim,)]),("total",dim,sum(v for names,v in terms.items() if dim in names))])
            for role,name,v in factors:
                rows.append(dict(routing_rule=rule,feedback=profile,metric=metric,geometry_id=model,stat=role,
                                 term=name,variance=v,total_variance=var,share=(v/var if var>0 else np.nan)))
        np.testing.assert_allclose(between+within,total,rtol=1e-9,atol=1e-12)
        nested.append(dict(routing_rule=rule,feedback=profile,metric=metric,total=total,between_geology=between,
                           mean_within_geology=within,between_share=between/total if total>0 else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(nested)


def crossgrid(records,out,cfg):
    with gzip.open(out/"paths.json.gz","rt",encoding="utf8") as f:paths=json.load(f)
    def reader(mode,steps):
        grid=Lattice(cfg["bounds_m"],steps)
        s=Supports(grid,cfg["bounds_m"],cfg["buffer_radius_m"],cfg["buffer_sample_step_m"],cfg["p90_step_m"])
        @lru_cache(None)
        def network(key):
            return s.describe([np.array(line) for line in paths[mode][key]])
        return network
    a,b=reader("core",cfg["core_step_m"]),reader("transfer",cfg["transfer_step_m"])
    key=KEY[1:]+["configuration"]
    x=records[records.panel=="transfer"][key+["path_id"]].merge(records[records.panel=="core"][key+["path_id"]],
                                      on=key,validate="one_to_one",suffixes=("_transfer","_core"))
    @lru_cache(None)
    def compare(first,second):
        u,v=a(first),b(second)
        return jaccard(u["buffer"],v["buffer"]),max(directed(u,v),directed(v,u))
    arr=[compare(first,second) for first,second in zip(x.path_id_core,x.path_id_transfer)]
    x["buffer_crossgrid"],x["p90_crossgrid_m"]=np.array(arr).T
    return x


def run(out):
    cfg=json.loads(DESIGN.read_text())
    records=pd.read_csv(out/"records.csv")
    q=decompose(records,cfg["dominance_tolerance"])
    core=q[q.panel=="core"]
    cond=conditions(core)
    spatial=core[core.metric.isin(SPATIAL)]
    pairs=spatial.pivot(index=[k for k in KEY if k!="routing_rule"]+["metric"],columns="routing_rule",values="dominance").reset_index()
    transitions=pairs.groupby(["feedback","metric","R0d","R4"]).size().rename("n").reset_index()
    var,nested=variance(core)
    cross=crossgrid(records,out,cfg)
    matched=q[q.metric.isin(["buffer_distance","p90_m"])].pivot(index=KEY[1:]+["metric"],columns="panel",values="dominance").dropna().reset_index()
    for name,frame in [("quartets",q),("conditions",cond),("rule_transitions",transitions),("variance",var),
                       ("variance_nested",nested),("cross_grid_distances",cross),("cross_grid_dominance",matched)]:
        frame.to_csv(out/(name+".csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
