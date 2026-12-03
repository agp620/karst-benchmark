"""Generate Figures 3--4 and the connectivity performance table from the frozen connectivity experiments."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from experiments.connectivity import DESIGN,OUT,RULES
from analysis.connectivity import core
from figures import probe_rule_label

DEST=Path(__file__).parent
COLORS=dict(R0d="#b65b26",R3="#90732c",R4="#237a7c",R5="#374f83",Rref="#444849")
HOST="#d7e5e6"; BED="#e7c496"


def fig3(out,dest,cfg):
    fig,ax=plt.subplots(2,2,figsize=(9.8,6.9),layout="constrained")
    a=ax[0,0]
    a.set_facecolor(HOST)
    a.axhspan(297.5,302.5,color=BED)
    a.plot([1325,1425],[262.5,312.5],"o-",color=COLORS["R0d"],lw=2)
    a.plot([1395,1405],[297.5,302.5],color="#392f25",lw=4)
    a.text(1330,305,"5 m barrier bed",va="bottom")
    a.set(xlim=(1315,1435),ylim=(255,325),xlabel="Easting (m)",ylabel="Elevation (m)",
          title="a   One grid edge skips both contacts")
    b=ax[0,1]
    v=pd.read_csv(out/"analytic_control.csv")
    pi=np.linspace(0,8,301)
    b.plot(pi,np.maximum(0,(pi-1)/(pi+1)),color=COLORS["R0d"],lw=2,label="Analytic")
    b.plot(v.pi_e,v.empirical,"o",mfc="white",mec=COLORS["R0d"],label="Uniform phase samples")
    b.axvline(1,color="#999999",ls=":",lw=1)
    b.set(xlabel=r"Normal span / bed thickness, $\Pi_e$",ylabel="Fraction of crossings missed",
          ylim=(-.04,.86),title="b   Normal span controls endpoint omission")
    b.legend(frameon=False)
    c=ax[1,0]
    c.set_facecolor(BED)
    c.add_patch(Circle((0,0),4,fc=HOST,ec=COLORS["R4"],lw=1.3))
    c.scatter([0],[0],color=COLORS["R4"],s=35,label="Central line")
    c.scatter([-5,5,0,0],[0,0,-5,5],marker="x",color=COLORS["R5"],s=45,label="5 m probes")
    c.set(aspect="equal",xlim=(-8,8),ylim=(-7,7),xlabel="Local easting (m)",ylabel="Local northing (m)",
          title="c   Probe locations at a 4 m radius window")
    c.legend(loc="upper left",bbox_to_anchor=(1.0,1),frameon=False,fontsize=8)
    d=ax[1,1]
    base = pd.read_csv(out/"summary.csv").query("scope == 'all'").set_index("rule")
    gates = pd.read_csv(out.parent/"mechanisms"/"sealed_graphs.csv")
    rates = [(name, base.loc[name, "fp_rate"], base.loc[name, "fn_rate"]) for name in ["R0d", "R3"]]
    for (rule, radius), group in gates.groupby(["rule", "radius_m"], sort=False):
        label = rule if rule != "R5b" else f"R5b\n{radius} m"
        rates.append((label, group.false_connected.sum()/(~group.reference_connected).sum(),
                      group.missed_connected.sum()/group.reference_connected.sum()))
    names, false, missed = zip(*rates)
    x = np.arange(len(names))
    d.bar(x-.18, 100*np.array(false), .36, color=COLORS["R0d"], label="False positives / 239 unreachable")
    d.bar(x+.18, 100*np.array(missed), .36, color=COLORS["R5"], label="False negatives / 53 reachable")
    d.set(xticks=x, xticklabels=names, ylabel="Conditional error rate (%)", ylim=(0,50),
          title="d   Opening and probe tests on the same graphs")
    d.legend(frameon=False,fontsize=8)
    fig.savefig(dest/"figure3_false_connectivity.pdf")
    plt.close(fig)


def fig4(out,dest,cfg):
    data=pd.read_csv(out/"records.csv")
    full=data[data.sealed]
    base=core(full,cfg)
    fig,axs=plt.subplots(2,3,figsize=(13.3,7.4),layout="constrained")
    a,b,c,d,e,f=axs.ravel()
    sample=full[full.geometry_id.eq("S1")]
    for rule in ["R0d","R3","R4"]:
        g=sample[sample.routing_rule.eq(rule)].groupby("pi_h").connected.mean()
        a.plot(g.index,g*100,"o-",color=COLORS[rule],label=probe_rule_label(rule, cfg["support_m"]),ms=4)
    a.set(xscale="log",xlabel=r"Relative bed thickness, $\Pi_h$",ylabel="False positives (%)",
          title="a   Continuous horizontal bed",ylim=(-4,104))
    a.legend(frameon=False)
    sample=base[base.geometry_id.eq("S3")]
    for rule in ["Rref","R5"]:
        g=sample[sample.routing_rule.eq(rule)].groupby("pi_w").connected.mean()
        b.plot(g.index,g*100,"o--" if rule=="Rref" else "s-",color=COLORS[rule],label=probe_rule_label(rule, cfg["support_m"]),ms=4)
    b.set(xscale="log",xlabel=r"Radius / horizontal spacing, $\Pi_w$",ylabel="Connected designs (%)",
          title="b   Cylindrical openings",ylim=(-4,104))
    b.legend(frameon=False)
    sample=base[base.case.str.startswith("F")]
    for rule in ["R0d","R4","Rref"]:
        g=sample[sample.routing_rule.eq(rule)].groupby("pi_f").connected.mean()
        c.plot(g.index,g*100,"o-",color=COLORS[rule],label=probe_rule_label(rule, cfg["support_m"]),ms=4)
    c.set(xlabel=r"Vertical throw / thickness, $\Pi_f$",ylabel="Connected designs (%)",
          title="c   Fault juxtaposition",ylim=(-4,104))
    c.legend(frameon=False)
    v=pd.read_csv(out/"cost_contrast_errors.csv")
    for rule in RULES[:-1]:
        s=v[v.routing_rule==rule]
        d.plot(s.pi_c,s.mean_abs_cost_pct,"o-",color=COLORS[rule],label=probe_rule_label(rule, cfg["support_m"]),ms=4)
    d.set(xscale="log",xticks=[2,6,20,100],xticklabels=["2","6","20","100"],
          xlabel=r"Lithologic cost ratio, $\Pi_c$",ylabel="Mean absolute cost error (%)",
          title="d   Finite-cost paths")
    d.legend(frameon=False,fontsize=8)
    # Each matrix cell is one actual graph, rather than a pooled phase average.
    subgroup=base[base.case.str.startswith("J")&(base.dx==50)]
    cases=["J25_4","J25_25","J75_4","J75_25"]
    orders=[(case,k) for case in cases for k in (6,26)]
    cm=ListedColormap(["#e7edf0","#589797","#c87a42","#625a90"])
    for ax,rule,letter in [(e,"R0d","e"),(f,"R5","f")]:
        t=subgroup[subgroup.routing_rule.eq(rule)].copy()
        t["class"]=np.select([t.connected&t.reference_connected,t.connected, t.reference_connected],[1,2,3],default=0)
        arr=t.pivot(index=["case","neighbors"],columns="phase",values="class").loc[orders,cfg["phases"]]
        ax.imshow(arr,vmin=-.5,vmax=3.5,cmap=cm,aspect="auto")
        for i,j in np.ndindex(arr.shape):
            val=arr.iloc[i,j]
            ax.text(j,i,["–","+","FP","FN"][val],ha="center",va="center",color="white" if val in (1,3) else "#283e49")
        labels=[f"{float(case.split('_')[0][1:])/50:g} / {float(case.split('_')[1])/50:g} / {k}" for case,k in orders]
        ax.set(xticks=np.arange(3),xticklabels=["0","¼","½"],yticks=np.arange(len(labels)),yticklabels=labels,
               xlabel="Grid phase (fraction of spacing)",ylabel=r"$\Pi_f$ / $\Pi_w$ / neighbors",
               title=f"{letter}   Window and fault, {probe_rule_label(rule, cfg['support_m'])}")
        ax.tick_params(axis="y",labelsize=8)
    fig.savefig(dest/"figure4_dimensionless_errors.pdf")
    plt.close(fig)


def table(out, dest):
    radius = json.loads(DESIGN.read_text())["support_m"]
    frame = pd.read_csv(out / "summary.csv").query("scope == 'all'").set_index("rule").loc[RULES].copy()
    frame.insert(0, "display_rule", [probe_rule_label(rule, radius) for rule in frame.index])
    frame.drop(columns="scope").to_csv(dest / "table2_algorithm_efficiency.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=OUT)
    parser.add_argument("--out",type=Path,default=DEST)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlelocation":"left",
                         "axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    config=json.loads(DESIGN.read_text())
    fig3(args.data,args.out,config)
    fig4(args.data,args.out,config)
    table(args.data, args.out)
