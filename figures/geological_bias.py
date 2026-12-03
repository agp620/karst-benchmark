"""Generate Figure 7 from the geological bias paired records and archived network paths."""
import argparse
import gzip
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.connectivity import core as core_graphs
from experiments.geological_bias import OUT, designs, variants
from routing.lattice import Lattice
from figures import probe_rule_label

DEST=Path(__file__).parent
TEAL="#21776f"
RUST="#ae5133"
BLUE="#3f6486"
GRAY="#838c91"
ORDER=["omit_horizontal","omit_dipping","add_window","omit_window","underthrow","overthrow"]
LABELS=["B1  Omit horizontal bed","B1  Omit dipping bed","B2  Add window","B2  Omit window","B3  Underestimate throw","B3  Overestimate throw"]


def figure(out, dest):
    cfg,prior=designs()
    r=pd.read_csv(out/"records.csv")
    decomp=pd.read_csv(out/"decomposition.csv")
    loc=pd.read_csv(out/"geological_exposure.csv")
    base=decomp.query("regime=='finite' and routing_rule=='R0d' and metric=='regret'")
    f,axes=plt.subplots(2,3,figsize=(13.9,7.8),layout="constrained")
    a,b,c,d,e,g=axes.flat
    means=100*base.groupby("variant")[["B_G","B_N","I_GN","B_total"]].mean().loc[ORDER]
    y=np.arange(len(ORDER))
    for col,offset,color,marker,label in [("B_G",-.18,TEAL,"o","Geology"),("B_N",0,BLUE,"s","Numerical"),
                                        ("I_GN",.18,RUST,"^","Interaction"),("B_total",0,"#222222","x","Total")]:
        a.plot(means[col],y+offset,ls="",marker=marker,ms=5,color=color,label=label)
    a.axvline(0,color=GRAY,lw=.6)
    a.set(yticks=y,yticklabels=LABELS,xlabel="Mean contribution to regret (percentage points)",ylim=(5.55,-.55))
    a.legend(frameon=False,fontsize=8,ncol=2,loc="upper right")
    a.set_title("a   Four-cell error decomposition",loc="left")
    ranks = pd.read_csv(out.parent/"mechanisms"/"path_rankings.csv")
    b.axhline(0, color=GRAY, lw=.7)
    b.axvline(0, color=GRAY, lw=.7)
    for order, color, marker in [("higher",RUST,"^"),("lower",TEAL,"o"),("tie",BLUE,"s")]:
        group = ranks[ranks.reference_order == order]
        b.scatter(100*group.biased_relative_difference, 100*group.reference_relative_difference,
                  s=23, color=color, marker=marker, alpha=.78, label=f"Reference {order} ({len(group)})")
    b.set_xscale("symlog", linthresh=.1)
    b.set_yscale("symlog", linthresh=.1)
    b.set(xlabel="Cost change on biased geology (% of optimum)",
          ylabel="Change on reference geology (% of optimum)")
    b.legend(frameon=False, fontsize=8, loc="best")
    b.set_title("b   Ranking the same two networks", loc="left")
    sealed=r.query("regime=='sealed' and geology=='biased'")
    rules=["R0d","R4","R5","Rref"]
    den=sealed[sealed.routing_rule=="Rref"].reference_connected.value_counts()
    for direction,offset,color,label in [("false_connection",-.18,RUST,f"False positives / {den[False]} unreachable"),
                                        ("missed_connection",.18,BLUE,f"False negatives / {den[True]} reachable")]:
        counts=sealed[sealed.reach_class==direction].groupby("routing_rule").size().reindex(rules,fill_value=0)
        bars=c.bar(np.arange(4)+offset,counts,.33,color=color,label=label)
        c.bar_label(bars,fontsize=8,padding=2)
    c.set(xticks=np.arange(4),xticklabels=[probe_rule_label(rule, cfg["r5_support_m"]) for rule in rules],ylim=(0,39),ylabel="Number of designs")
    c.legend(frameon=False,fontsize=8)
    c.set_title("c   Sealed-bed reachability errors",loc="left")
    case=r.query("variant=='add_window' and endpoint_id=='E4' and field_seed==20261202 and regime=='finite'")
    with gzip.open(out/"paths.json.gz","rt") as stream:
        paths=json.load(stream)
    grid=Lattice(prior["bounds_m"],prior["core_step_m"])
    _,models,_=variants(cfg)
    bed=models["S3_closed"].beds[0]
    mid=models["S3_closed"].anchor[2]+bed.offset_m
    d.axhspan(mid-bed.thickness_m/2,mid+bed.thickness_m/2,facecolor="#ead4ae",alpha=.75,label="Reference barrier bed")
    for geology,rule,line,color,label in [("truth","Rref","-",TEAL,"Reference-graph optimum"),
                    ("biased","R0d","--",BLUE,"False window, R0d"),("biased","R4",":",RUST,"False window, R4")]:
        row=case[(case.geology==geology)&(case.routing_rule==rule)].iloc[0]
        points=grid.xyz[paths[row.path_id][0]]
        d.plot(points[:,0],points[:,2],color=color,ls=line,lw=2,label=label)
    d.scatter([points[0,0],points[-1,0]],[points[0,2],points[-1,2]],s=18,color="#272727",zorder=4)
    d.set(xlabel="Easting (m)",ylabel="Elevation (m)",ylim=(215,405))
    d.legend(frameon=False,fontsize=8,loc="upper left")
    d.set_title("d   Added window, E4, first inlet",loc="left")
    biased=case[case.geology=="biased"].set_index("routing_rule").loc[["R0d","R4"]]
    case_values = []
    for col,color,label,prefix in [("reference_cost",RUST,"Reference geology","Reference"),
                                   ("model_reference_cost",TEAL,"Biased geology","Bias")]:
        values = biased[col].to_numpy()
        endpoint, integrated = values
        delta = integrated - endpoint
        case_values.append(dict(geology=prefix, endpoint_cost=endpoint, integrated_cost=integrated,
                                cost_change=delta, cost_change_pct=100 * delta / endpoint))
        pct = 100 * values / endpoint
        e.plot([0,1],pct,"o-",color=color,label=label)
        for i in range(2):
            e.annotate(f"{values[i]:,.2f}",(i,pct[i]),textcoords="offset points",
                       xytext=(0,6 if col=="reference_cost" else -11),ha="center",color=color,fontsize=8)
    e.set(xlim=(-.22,1.22),ylim=(95,113),xticks=[0,1],xticklabels=["R0d","R4"],ylabel="Cost index (R0d = 100 in each geology)")
    e.legend(frameon=False,fontsize=8,loc="upper left")
    e.set_title("e   Network cost under each geology",loc="left")
    tiers=["reference_path","competitive_only","outside_band"]
    for off,color,frame,label in [(-.18,TEAL,loc,"All biases"),(.18,RUST,loc[loc.bias=="B2"],"Window biases")]:
        result=frame.groupby("exposure").over_one_percent.agg(["sum","size"]).loc[tiers]
        bars=g.bar(np.arange(3)+off,result["sum"]/result["size"],.33,color=color,label=label)
        g.bar_label(bars,[f"{i}/{j}" for i,j in result.itertuples(index=False,name=None)],fontsize=8,padding=3)
    g.set(xticks=range(3),xticklabels=["On selected\noptimum","5% edge set\nonly","Outside\n5% edge set"],ylim=(0,1.24),yticks=[0,.25,.5,.75,1.],
          ylabel="Fraction with reference regret > 1%")
    g.legend(frameon=False,fontsize=8,loc="upper right")
    g.set_title("f   Exposure to changed edges",loc="left")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(case_values).to_csv(dest / "figure7_case_values.csv", index=False)
    f.savefig(dest/"figure7_geology_numerical_interaction.pdf")
    plt.close(f)


def design_table(out, dest):
    results = out.parent
    connectivity = pd.read_csv(results / "connectivity/records.csv")
    config = json.loads((Path(__file__).resolve().parents[1] / "configs/connectivity.json").read_text())
    graphs = connectivity.query("routing_rule == 'Rref' and sealed")
    core = core_graphs(graphs, config)
    quartets = pd.read_csv(results / "uncertainty_propagation/quartets.csv").query(
        "metric == 'occupied_distance' and routing_rule == 'R4' and feedback == 'updated'")
    primary = quartets[quartets.panel == "core"]
    bias = pd.read_csv(out / "records.csv")
    rows = {
        "connectivity": dict(geometries=core.case.nunique(), core_graphs=len(core), additional_graphs=len(graphs)-len(core),
                             total_graphs=len(graphs), network_records=len(connectivity)),
        "terminal_remapping": dict(geometries=primary.geometry_id.nunique(), terminal_sets=primary.endpoint_id.nunique(),
                                   field_seeds=primary.field_seed.nunique(), core_quartets=len(primary),
                                   transfer_quartets=int(quartets.panel.eq("transfer").sum())),
        "interpretation_bias": dict(bias_classes=bias.bias.nunique(), variants=bias.variant.nunique(),
                                    matched_designs=len(bias[["variant", "endpoint_id", "field_seed"]].drop_duplicates()),
                                    core_configurations=len(bias.query("regime == 'finite' and routing_rule in ['R0d', 'Rref']")),
                                    network_records=len(bias)),
    }
    records = [(experiment, quantity, count) for experiment, quantities in rows.items()
               for quantity, count in quantities.items()]
    pd.DataFrame(records, columns=["experiment", "quantity", "count"]).to_csv(
        dest / "table2_matched_designs.csv", index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--dest",type=Path,default=DEST)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"pdf.fonttype":42})
    figure(args.out,args.dest)
    design_table(args.out, args.dest)
