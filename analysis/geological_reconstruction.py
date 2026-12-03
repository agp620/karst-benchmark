"""Paired propagation, fixed-endpoint numerical attribution and geology--network response."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from experiments.geological_reconstruction import OUT

MODEL=["fit_id","geometry_id","concept_id","layout","observation_seed","holes"]
PAIR=MODEL+["endpoint_id","field_seed"]
METRICS=["regret","reference_cost","node_distance","buffer_distance","p90_m","truth_weak_m","network_length","shared_fraction"]
COMMON=["regret","reference_cost","true_node_distance","true_buffer_distance","true_p90_m","truth_weak_m","network_length","shared_fraction"]


def run(out):
    r=pd.read_csv(out/"records.csv")
    g=pd.read_csv(out/"geology.csv").rename(columns={"concept":"concept_id"})
    quartet=[]
    numerical=[]
    for metric in METRICS:
        v=r.pivot(index=PAIR+["routing_rule"],columns="configuration",values=metric)
        field=v.C10-v.C00
        mapping=v.C01-v.C00
        joint=v.C11-v.C00
        inter=joint-field-mapping
        quartet.append(v.assign(metric=metric,field=field,mapping=mapping,interaction=inter,joint=joint,
                                symmetric_field=field+inter/2,symmetric_mapping=mapping+inter/2).reset_index())
    for metric in COMMON:
        fixed=r[r.configuration.isin(["C00","C10"])].pivot(index=PAIR,columns=["configuration","routing_rule"],values=metric)
        u,v=fixed["C00","Rref"],fixed["C10","Rref"]
        for rule in ["R0d","R4"]:
            s,t=fixed["C00",rule],fixed["C10",rule]
            geology=v-u
            numerical.append(pd.DataFrame(dict(metric=metric,routing_rule=rule,B_G=geology,B_N=s-u,
                        I_GN=t-v-s+u,B_total=t-u,Y_truth_ref=u,Y_recon_ref=v,Y_truth_method=s,Y_recon_method=t)).reset_index())
    q,n=pd.concat(quartet,ignore_index=True),pd.concat(numerical,ignore_index=True)
    np.testing.assert_allclose(q.symmetric_field+q.symmetric_mapping,q.joint,atol=1e-9)
    np.testing.assert_allclose(n.B_G+n.B_N+n.I_GN,n.B_total,atol=1e-8)
    rows=[]
    for conf in ["C10","C11"]:
        sub=r[(r.routing_rule=="Rref")&(r.configuration==conf)]
        model=sub.groupby(MODEL).agg(regret_mean=("regret","mean"),regret_median=("regret","median"),
                  p90_median_m=("true_p90_m","median"),regret_max=("regret","max"),
                  moved_designs=("max_move_m",lambda x:(x>0).sum()),designs=("regret","size")).reset_index()
        rows.append(model.assign(configuration=conf))
    quality=pd.concat(rows,ignore_index=True).merge(g,on=MODEL,validate="many_to_one")
    corr=[]
    for (name,concept,conf),block in quality.groupby(["geometry_id","concept_id","configuration"]):
        for variable in ["voxel_accuracy","macro_f1","weak_recall","interface_mae_m","thickness_mae_m",
                         "window_symmetric_difference_m2","host_component_delta"]:
            x=block[variable]
            y=block.regret_mean
            ok=x.notna()&y.notna()
            varying=ok.sum()>2 and x[ok].max()-x[ok].min()>1e-10 and y[ok].max()-y[ok].min()>1e-10
            rho=spearmanr(x[ok],y[ok]).statistic if varying else np.nan
            corr.append(dict(geometry_id=name,concept_id=concept,configuration=conf,geology_metric=variable,
                             models=int(ok.sum()),rho=rho))
    for name,data in [("quartets",q),("error_decomposition",n),("model_response",quality),("geology_regret_correlations",pd.DataFrame(corr))]:
        data.to_csv(out/(name+".csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
