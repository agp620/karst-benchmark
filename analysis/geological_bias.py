"""Four-cell attribution, method correction and local exposure on matched networks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.geological_bias import OUT, designs

PAIR = ["bias","variant","endpoint_id","field_seed"]
KEY = PAIR+["regime"]
METRICS = ["regret","reference_cost","node_distance","buffer_distance","p90_m","network_length",
           "truth_weak_m","shared_fraction","connected","reference_feasible"]
METHODS = ["R0d","R4","R5"]


def decomposition(records, tol):
    rows=[]
    for metric in METRICS:
        table=records.pivot(index=KEY,columns=["geology","routing_rule"],values=metric).astype(float)
        for method in METHODS:
            u,v = table["truth","Rref"],table["biased","Rref"]
            s,t = table["truth",method],table["biased",method]
            g,n,joint=v-u,s-u,t-u
            interaction=t-v-s+u
            complete=table.loc[:,[("truth","Rref"),("biased","Rref"),("truth",method),("biased",method)]].notna().all(axis=1)
            np.testing.assert_allclose((g+n+interaction)[complete],joint[complete],rtol=1e-10,atol=1e-9)
            rows.append(pd.DataFrame(dict(Y_star_ref=u,Y_bias_ref=v,Y_star_method=s,Y_bias_method=t,
                     B_G=g,B_N=n,I_GN=interaction,B_total=joint,numerical_on_biased=t-v,all_defined=complete,
                     compensated=complete & (abs(joint)<abs(g)-tol) & (g*(t-v)<0),
                     metric=metric,routing_rule=method)).reset_index())
    return pd.concat(rows,ignore_index=True)


def direction(delta, tol):
    return np.select([delta.isna(),delta < -tol,delta > tol],["undefined","lower","higher"],default="equal")


def correction(records,cfg):
    rows=[]
    for metric in ["regret","node_distance","buffer_distance","p90_m"]:
        table=records.pivot(index=KEY+["geology"],columns="routing_rule",values=metric)
        tol=cfg["spatial_atol_m"] if metric=="p90_m" else cfg["comparison_atol"]
        for method in ("Rref","R4","R5"):
            delta=table[method]-table.R0d
            rows.append(pd.DataFrame(dict(metric=metric,routing_rule=method,R0d=table.R0d,
                            corrected=table[method],change=delta,direction=direction(delta,tol))).reset_index())
    return pd.concat(rows,ignore_index=True)


def run(out):
    cfg,prior=designs()
    records=pd.read_csv(out/"records.csv")
    if records.duplicated(KEY+["geology","routing_rule"]).any():
        raise ValueError("Repeated matrix cell")
    dec=decomposition(records,cfg["comparison_atol"])
    cor=correction(records,cfg)
    summary=cor.groupby(["regime","geology","metric","routing_rule","direction"]).size().unstack(fill_value=0)
    truth=records.query("regime=='finite' and geology=='biased' and routing_rule=='Rref'")
    local=pd.read_csv(out/"exposure.csv").merge(truth[PAIR+["regret","p90_m","node_distance","truth_weak_m"]],
                                               on=PAIR,validate="one_to_one")
    local["positive_regret"]=local.regret>cfg["comparison_atol"]
    local["changed_geometry"]=local.node_distance>cfg["comparison_atol"]
    local["over_one_percent"]=local.regret>.01
    local["over_one_vertical_step"]=local.p90_m>prior["core_step_m"][2]+cfg["spatial_atol_m"]
    for name,frame in [("decomposition",dec),("corrections",cor),("correction_counts",summary.reset_index()),
                       ("geological_exposure",local)]:
        frame.to_csv(out/(name+".csv"),index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
