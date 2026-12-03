"""Conditional transfer of field/terminal propagation and reference corridor agreement."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.comparison_design import OUT

KEY=["geometry_id","perturbation_id","endpoint_id","field_seed"]
METRICS=["node_distance","p90_m","original_graph_regret","network_length","shared_fraction"]


def run(out):
    r=pd.read_csv(out/"records.csv")
    rows=[]
    counts=[]
    for metric in METRICS:
        p=r.pivot(index=KEY+["moved","routing_rule"],columns="configuration",values=metric)
        field=p.C10-p.C00
        mapping=p.C01-p.C00
        joint=p.C11-p.C00
        interaction=joint-field-mapping
        tol=1e-7 if metric=="p90_m" else 1e-9
        dominance=np.select([field-mapping>tol,mapping-field>tol],["field","mapping"],default="tie")
        rows.append(p.assign(metric=metric,field=field,mapping=mapping,joint=joint,interaction=interaction,
                             dominance=dominance if metric in ["node_distance","p90_m"] else "").reset_index())
    q=pd.concat(rows,ignore_index=True)
    spatial=q[q.metric.isin(["node_distance","p90_m"])].copy()
    spatial["panel"]=np.where(spatial.geometry_id=="S5","holdout","controls")
    for key,frame in spatial.groupby(["panel","metric","moved"]):
        pairs=frame.pivot(index=KEY,columns="routing_rule",values="dominance")
        for rule in pairs:
            counts.append(dict(panel=key[0],metric=key[1],moved=key[2],routing_rule=rule,n=len(pairs),
                               field=int((pairs[rule]=="field").sum()),mapping=int((pairs[rule]=="mapping").sum()),
                               tie=int((pairs[rule]=="tie").sum()),agree_R4=int((pairs[rule]==pairs.R4).sum()),
                               reversed_R4=int(((pairs[rule]!=pairs.R4)&(pairs[rule]!="tie")&(pairs.R4!="tie")).sum())))
    np.testing.assert_allclose(q.field+q.mapping+q.interaction,q.joint,atol=1e-9)
    q.to_csv(out/"quartets.csv",index=False)
    pd.DataFrame(counts).to_csv(out/"generator_agreement.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    run(p.parse_args().out)
