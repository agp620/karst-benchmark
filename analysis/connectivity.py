"""connectivity conditional rates, accuracy/cost summaries and a single-edge phase control."""
import argparse
import json
import numpy as np
import pandas as pd
from experiments.connectivity import DESIGN, OUT, RULES
from geology.synthetic_models import load_models
from reference.planar_paths import exact_edges


def phase_control(cfg):
    geocfg,models=load_models()
    m=models["S1"]
    h=m.beds[0].thickness_m
    rows=[]
    n=cfg["analytic_phases"]
    for pie in cfg["analytic_pi_e"]:
        distance=h*pie
        # Translate both endpoints together against one fixed horizontal bed,
        # conditional on the segment overlapping the weak layer.
        start=(np.arange(n)+.5)/n*(h+distance)-distance-h/2
        a=np.tile(np.array(m.anchor,float),(n,1))
        a[:,2]+=start
        b=a+[100.,0.,distance]
        truth,_=exact_edges(geocfg["models"]["S1"],m.anchor,a,b)
        hit=m.weak(a)|m.weak(b)
        assert (truth>0).all()
        predicted=max(0.,(pie-1)/(pie+1))
        empirical=(~hit).mean()
        assert abs(empirical-predicted)<=2/n
        rows.append(dict(pi_e=pie,phases=n,unpriced=(~hit).sum(),predicted=predicted,empirical=empirical))
    return pd.DataFrame(rows)


def rates(g,truth="reference_connected"):
    pred=g.connected.to_numpy(bool); ref=g[truth].to_numpy(bool)
    no=int((~ref).sum()); yes=int(ref.sum())
    fp=int((pred&~ref).sum()); fn=int((~pred&ref).sum())
    return dict(attempts=len(g),negatives=no,positives=yes,false_connected=fp,missed_connected=fn,
                fp_rate=fp/no if no else np.nan,fn_rate=fn/yes if yes else np.nan)


def rate_table(data,keys,truth="reference_connected"):
    rows=[]
    for labels,group in data.groupby(keys,sort=False):
        if not isinstance(labels,tuple):
            labels=(labels,)
        rows.append(dict(zip(keys,labels))|rates(group,truth))
    return pd.DataFrame(rows)


def core(data,cfg):
    return data[data.neighbors.isin(cfg["neighbors"]) & data.phase.isin(cfg["phases"]) &
                data[["dx","dz"]].apply(tuple,axis=1).isin([(x,z) for x,_,z in cfg["steps_m"]])]


def summarize(out):
    cfg=json.loads(DESIGN.read_text())
    data=pd.read_csv(out/"records.csv")
    sealed=data[data.sealed]
    stats=[]
    for scope,subset in [("all",data),("balanced",core(data,cfg))]:
        for rule in RULES:
            g=subset[subset.routing_rule==rule]
            finite=g[~g.sealed]
            stats.append(dict(scope=scope,rule=rule,**rates(g[g.sealed]),
                 finite_n=len(finite),mean_abs_cost_pct=100*finite.relative_cost_error.abs().mean(),
                 mean_abs_weak_error_m=finite.weak_length_error_m.abs().mean(),
                 median_p90_m=finite.p90_m.median(),invalid_sealed_paths=g[g.sealed].reference_invalid_path.sum(),
                 median_ms=1000*g.runtime.median(),median_price_ms=1000*g.geometry_s.median(),
                 median_search_ms=1000*g.search_s.median(),points_per_edge=(g.point_queries/g.edges).median(),
                 median_point_queries=g.point_queries.median(),median_edge_queries=g.edge_queries.median()))
    pd.DataFrame(stats).to_csv(out/"summary.csv",index=False)
    rate_table(sealed,["case","pi_h","pi_f","pi_w","dx","dz","phase","neighbors","routing_rule"]).to_csv(out/"sealed_connectivity_rates.csv",index=False)
    rate_table(sealed.query("routing_rule=='Rref'"),["case","dx","dz","neighbors"],"continuous_connected").to_csv(out/"grid_representation_errors.csv",index=False)
    finite=data[~data.sealed].copy()
    finite["abs_cost_pct"]=100*finite.relative_cost_error.abs()
    finite.groupby(["routing_rule","pi_c"]).agg(n=("case","size"),mean_abs_cost_pct=("abs_cost_pct","mean"),
             mean_abs_weak_m=("weak_length_error_m",lambda x:x.abs().mean()),median_p90_m=("p90_m","median")).to_csv(out/"cost_contrast_errors.csv")
    phase_control(cfg).to_csv(out/"analytic_control.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=type(OUT),default=OUT)
    summarize(parser.parse_args().out)
