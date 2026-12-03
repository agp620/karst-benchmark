"""Figure 9 and Table 3 from the frozen cross-generator and timing panels."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from experiments.comparison_design import OUT, ROOT, setup
from figures import probe_rule_label

COLORS={"M0":"#787e82","M1":"#a25513","R4":"#136864","R5":"#7566a1","pyKasso":"#21578a"}


def figure(out,dest):
    cfg,_,grid,models,_,_=setup()
    all_records=pd.read_csv(out/"records.csv")
    records=all_records.drop_duplicates(["task","routing_rule"])
    c=pd.read_csv(out/"corridors.csv").drop_duplicates(["task","routing_rule","epsilon"])
    t=pd.read_csv(out/"generator_agreement.csv").query("moved and metric=='node_distance'").set_index(["panel","routing_rule"])
    fig,axes=plt.subplots(2,2,figsize=(10.0,6.8),layout="constrained")
    (a,b),(d,e)=axes
    x=np.linspace(*cfg["bounds_m"][0],681)
    z=np.linspace(*cfg["bounds_m"][2],226)
    xx,zz=np.meshgrid(x,z)
    s5=models["S5_base"]
    weak=s5.weak(np.stack((xx,np.full_like(xx,1000),zz),axis=-1))
    a.pcolormesh(x,z,weak,cmap=ListedColormap(["#faf9f6","#dcc5a6"]),shading="nearest",rasterized=True)
    for fault in s5.faults:
        a.plot(fault.x_m-(z-s5.anchor[2])/np.tan(np.deg2rad(fault.dip_deg)),z,ls=":",c="#6f574d",lw=1)
    sample=all_records.query("geometry_id=='S5' and endpoint_id=='E1' and perturbation_id=='shift' and configuration=='C00' and field_seed==20261202").set_index("routing_rule")
    with gzip.open(out/"paths.json.gz","rt") as f:
        graph=[grid.xyz[line] for line in json.load(f)[sample.loc["R4","path_id"]]]
    with gzip.open(out/"native_paths.json.gz","rt") as f:
        native=next(row["raw"] for row in json.load(f) if row["task"]==sample.loc["pyKasso","task"])
    for rule,pair,style in [("R4",graph,"-"),("pyKasso",native,"--")]:
        for j,path in enumerate(pair):
            line=np.asarray(path)
            a.plot(line[:,0],line[:,2],style,lw=1.8,c=COLORS[rule],label=rule if j==0 else None)
    for j,line in enumerate(graph):
        a.scatter(*line[0,[0,2]],s=22,c="#20252a",marker="o",label="Inlet" if j==0 else None,zorder=5)
    a.scatter(*graph[0][-1,[0,2]],s=35,c="#20252a",marker="v",label="Outlet",zorder=5)
    a.set(xlabel="Easting (m)",ylabel="Elevation (m)",xlim=(650,2350),ylim=(100,550))
    a.set_title("a   S5 section and projected routes",loc="left")
    a.legend(ncol=2,fontsize=8,loc="lower right",frameon=True,framealpha=.9)
    items=[("controls","R4"),("controls","pyKasso"),("holdout","R4"),("holdout","pyKasso")]
    left=np.zeros(4)
    for col,color,label in [("field","#447c78","Field"),("mapping","#cb8d47","Mapping"),("tie","#d7d9d7","Tie")]:
        fractions=np.array([t.loc[key,col]/t.loc[key,"n"] for key in items])
        b.barh(range(4),fractions,left=left,color=color,label=label,height=.65)
        for k,(share,start) in enumerate(zip(fractions,left)):
            if share>.045:
                b.text(start+share/2,k,str(int(t.loc[items[k],col])),ha="center",va="center",fontsize=8,
                       color="white" if col=="field" else "#20252a")
        left+=fractions
    b.set(yticks=range(4),yticklabels=["S1–S4   R4","S1–S4   pyKasso","S5   R4","S5   pyKasso"],xlim=(0,1),xlabel="Fraction of comparisons with remapped terminals")
    b.invert_yaxis()
    b.legend(ncol=3,frameon=False,loc="lower center",bbox_to_anchor=(.5,1.0),fontsize=8)
    b.set_title("b   Larger node-set Jaccard distance",loc="left",pad=24)
    methods=list(COLORS)
    for i,rule in enumerate(methods):
        sub=records[(records.geometry_id=="S5")&(records.routing_rule==rule)].sort_values("task")
        v=np.maximum(sub.graph_regret.to_numpy(),0)*100
        # Deterministic offsets make coincident zeroes visible without altering the data.
        offsets=.4*(np.arange(len(v))%13/12-.5)
        d.scatter(i+offsets,v,s=9,c=COLORS[rule],alpha=.36,edgecolors="none",rasterized=True)
        d.plot([i-.26,i+.26],[np.median(v)]*2,color="#222222",lw=2)
    d.set(xticks=range(len(methods)),xticklabels=[probe_rule_label(rule, cfg["probe_radius_m"]) for rule in methods],ylabel="Cost above graph minimum (%)",
          yscale="symlog",ylim=(-.05,360))
    d.set_yticks([0,1,10,100,300],labels=["0","1","10","100","300"])
    d.set_title("c   S5 cost relative to the full reference graph",loc="left")
    for rule in methods:
        med=c[(c.geometry_id=="S5")&(c.routing_rule==rule)].groupby("epsilon").reference_overlap.median()
        e.plot(100*med.index,med.values,marker={"R4":"o","R5":"x"}.get(rule,"."),ls="--" if rule=="R5" else "-",
               lw=1.3,c=COLORS[rule],label=probe_rule_label(rule, cfg["probe_radius_m"]),ms=5)
    e.set(xticks=[1,3,5],xlim=(.7,5.3),ylim=(0,1.04),xlabel="Near-optimal tolerance (%)",ylabel="Median Jaccard overlap with reference")
    e.set_title("d   S5 near-optimal node corridors",loc="left")
    e.legend(ncol=3,frameon=False,fontsize=8,loc="lower right")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(dest/"figure9_generator_holdout.pdf")
    plt.close(fig)


def table(out, dest):
    radius = json.loads((ROOT/"configs/generator_comparison.json").read_text())["probe_radius_m"]
    raw=pd.read_csv(out/"routing_performance.csv")
    design=raw.groupby(["geometry_id","endpoint_id","rule"]).median(numeric_only=True)
    summary=design.groupby("rule").median(numeric_only=True)
    rows = []
    for rule in ["M0", "M1", "R4-full", "R4-screen", "R5", "Rref", "pyKasso"]:
        values = summary.loc[rule]
        speedup = {"R4-full": 1.0, "R4-screen": values.screen_speedup}.get(rule)
        rows.append(dict(method=rule, display_method=probe_rule_label(rule, radius),
                         time_ms=values.runtime * 1000, rss_mib=values.peak_memory / 2**20,
                         edge_integrals=values.edge_queries, geological_queries=values.point_queries,
                         pruned_pct=100 * values.pruning_ratio if rule in ("R4-full", "R4-screen") else None,
                         speedup=speedup, gap_pct=100 * max(0, values.regret)))
    pd.DataFrame(rows).to_csv(dest / "table3_computational_efficiency.csv", index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--dest",type=Path,default=ROOT/"figures")
    args=p.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"pdf.fonttype":42})
    figure(args.out,args.dest)
    table(args.out, args.dest)
