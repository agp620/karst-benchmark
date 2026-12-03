"""Create manuscript Figures 5 and 6 from matched uncertainty propagation networks."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from experiments.uncertainty_propagation import DESIGN, OUT
from geology.synthetic_models import load_models
from routing.lattice import Lattice

DEST = Path(__file__).parent
FIELD, MAP, TIE = "#226e70", "#bc6637", "#cbd1d1"
BLUE, PURPLE = "#235b83", "#734d82"
ORDER = ["field", "mapping", "tie"]


def example_figure(out, dest, cfg):
    records = pd.read_csv(out/"records.csv")
    example = records.query("panel=='core' and geometry_id=='S3' and perturbation_id=='P5_high' "
                            "and endpoint_id=='E4' and field_seed==20261202 and routing_rule=='R4'")
    with gzip.open(out/"paths.json.gz", "rt") as stream:
        paths = json.load(stream)["core"]
    grid = Lattice(cfg["bounds_m"], cfg["core_step_m"])
    base_window = load_models()[1]["S3"].beds[0].windows[0]
    fig = plt.figure(figsize=(12,8),layout="constrained")
    layout = fig.add_gridspec(2,3,width_ratios=[1,1,.85])
    names = [("a   C00", "base field, base terminals"), ("b   C10", "shifted field, base terminals"),
             ("c   C01", "base field, mapped terminals"), ("d   C11", "shifted field, mapped terminals")]
    active = example[example.feedback=="updated"].set_index("configuration")
    for k, (label, name) in enumerate(names):
        panels = layout[k//2,k%2].subgridspec(2,1,height_ratios=[2,1],hspace=.03)
        ax = fig.add_subplot(panels[0])
        elevation = fig.add_subplot(panels[1],sharex=ax)
        code = label[-3:]
        shift = cfg["levels"]["P5"][1][0] if code[1]=="1" else 0
        ax.add_patch(Circle((base_window.x_m+shift, base_window.y_m), base_window.radius_m,
                            facecolor="#e5f0ef", edgecolor=FIELD, lw=1.1))
        for index, (line, color) in enumerate(zip(paths[active.at[code,"path_id"]], (BLUE, PURPLE))):
            p = grid.xyz[line]
            ax.plot(p[:,0], p[:,1], color=color, lw=1.9, zorder=3, ls="-" if index==0 else "--")
            elevation.plot(p[:,0], p[:,2], color=color, lw=1.7, ls="-" if index==0 else "--")
            elevation.scatter(p[0,0],p[0,2],marker="^",s=25,color=color,zorder=3)
            ax.scatter(*p[0,:2], marker="^", color=color, s=33, zorder=4)
            ax.annotate(f"{p[0,2]:.0f}", p[0,:2], xytext=(3,5), textcoords="offset points", fontsize=8)
        ax.scatter(*p[-1,:2], marker="s", s=32, color="#2f3031", zorder=4)
        elevation.scatter(p[-1,0],p[-1,2],marker="s",s=24,color="#2f3031",zorder=4)
        ax.annotate(f"{p[-1,2]:.0f}",p[-1,:2],xytext=(3,5),textcoords="offset points",fontsize=8)
        ax.set(xlim=(1150,1900), ylim=(850,1300), aspect="equal", ylabel="Northing (m)")
        ax.tick_params(axis="x",labelbottom=False)
        elevation.set(ylim=(220,380),yticks=[250,300,350],xlabel="Easting (m)",ylabel="Elevation (m)")
        ax.set_title(label+"   "+name, fontsize=9, loc="left")
    axes = [fig.add_subplot(layout[i,2]) for i in range(2)]
    codes = ["C10","C01","C11"]
    colors = [TIE, FIELD]
    for j, (profile,g) in enumerate(example.groupby("feedback",sort=True)):
        y = g.set_index("configuration").loc[codes,"occupied_distance"]
        axes[0].bar(np.arange(3)+(j-.5)*.34, y, .34, color=colors[j], label=profile.capitalize())
    axes[0].set(xticks=np.arange(3), xticklabels=codes, ylim=(0,1), ylabel="Node-set Jaccard distance from C00")
    axes[0].set_title("e   Preferred elevation profile",loc="left")
    axes[0].legend(frameon=False)
    entries = active.occupied_distance
    interaction = entries.C11-entries.C10-entries.C01
    contributions = [entries.C10+interaction/2,entries.C01+interaction/2]
    axes[1].barh([1], [contributions[0]], color=FIELD, height=.38)
    axes[1].barh([1], [contributions[1]], left=contributions[0], color=MAP, height=.38)
    axes[1].text(contributions[0]/2,1,f"Field\n{contributions[0]:.3f}",ha="center",va="center",color="white")
    axes[1].text(contributions[0]+contributions[1]/2,1,f"Mapping\n{contributions[1]:.3f}",
                 ha="center",va="center",color="white")
    axes[1].text(.02,.47,f"Joint change  {entries.C11:.3f}\nInteraction  {interaction:+.3f}",va="center")
    axes[1].set(xlim=(0,1), ylim=(0,1.5), yticks=[], xlabel="Symmetric contributions to joint change")
    axes[1].set_title("f   Updated profile",loc="left")
    fig.savefig(dest/"figure5_four_configurations.pdf")
    plt.close(fig)


def box(ax, groups, position, color, width):
    plot = ax.boxplot(groups, positions=position, widths=width, whis=(10,90),
                      showfliers=False, patch_artist=True, manage_ticks=False,
                      medianprops={"color":"#1d2525","linewidth":1.2})
    for patch in plot["boxes"]:
        patch.set(facecolor=color,edgecolor=color,alpha=.8)


def dominance_figure(out, dest):
    qs = pd.read_csv(out/"quartets.csv")
    qs = qs.query("panel=='core' and metric=='occupied_distance'")
    updated = qs.query("feedback=='updated' and routing_rule=='R4'")
    fig, ax = plt.subplots(2,2,figsize=(9.8,7.3),layout="constrained")
    a,b,c,d = ax.flat
    counts = pd.crosstab(updated.geometry_id,updated.dominance).reindex(columns=ORDER)
    left = np.zeros(len(counts))
    for label,color in zip(ORDER,[FIELD,MAP,TIE]):
        val = counts[label].to_numpy()
        a.barh(counts.index,val,left=left,color=color,label=label.capitalize())
        for i,n in enumerate(val):
            a.text(left[i]+n/2,i,str(n),ha="center",va="center",fontsize=8,
                   color="black" if label=="tie" else "white")
        left += val
    a.invert_yaxis()
    a.set(xlim=(0,144),xlabel="Matched comparisons per geology")
    a.legend(ncol=3,frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,1))
    a.set_title("a   Larger node-set Jaccard distance",loc="left",pad=23)
    effects = pd.read_csv(out.parent/"mechanisms"/"paired_feedback.csv").query("moved").copy()
    effects["shift"] = effects.mean_profile_shift_m > 12.5
    pairs = effects.groupby("shift")[["fixed_mapping", "updated_mapping"]].agg("sum")
    counts = effects.groupby("shift").size()
    x = np.arange(len(counts))
    for j, name in enumerate(["fixed", "updated"]):
        values = pairs[name+"_mapping"]
        bars = b.bar(x+(j-.5)*.34, 100*values/counts, .34, color=[TIE, MAP][j], label=name.capitalize())
        b.bar_label(bars, labels=[f"{n}/{den}" for n, den in zip(values,counts)], fontsize=8, padding=2)
    b.set(xticks=x, xticklabels=["Up to 12.5 m", "Above 12.5 m"], ylim=(0,100),
          xlabel="Mean absolute profile shift", ylabel="Remapping dominates (%)")
    b.legend(frameon=False, fontsize=8, ncol=2)
    b.set_title("b   Profile update in 56 remapped designs", loc="left")
    transitions = pd.read_csv(out/"rule_transitions.csv").query("feedback=='updated' and metric=='occupied_distance'")
    matrix = transitions.pivot(index="R0d",columns="R4",values="n").reindex(index=ORDER,columns=ORDER).fillna(0)
    c.imshow(matrix,cmap="Blues",vmin=0,vmax=matrix.max().max(),aspect="auto")
    for (i,j),v in np.ndenumerate(matrix.to_numpy()):
        c.text(j,i,f"{int(v)}",ha="center",va="center",color="white" if v>matrix.max().max()*.55 else "black")
    labels = [s.capitalize() for s in ORDER]
    c.set(xticks=range(3),xticklabels=labels,yticks=range(3),yticklabels=labels,xlabel="R4 classification",ylabel="R0d classification")
    c.set_title("c   Effect of the edge-cost rule",loc="left")
    moved_only = updated[updated.moved]
    models = sorted(updated.geometry_id.unique())
    box(d,[moved_only.loc[moved_only.geometry_id==g,"interaction"] for g in models],np.arange(4),MAP,.5)
    d.axhline(0,color="#666666",lw=.7,ls=":")
    d.set(xticks=range(4),xticklabels=[f"{g}\n(n={sum(moved_only.geometry_id==g)})" for g in models],
          ylabel="Field × mapping interaction",xlabel="Geology, remapped cases")
    d.set_title("d   Nonadditivity of the two pathways",loc="left")
    fig.savefig(dest/"figure6_mechanism_dominance.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42})
    example_figure(args.out,args.dest,json.loads(DESIGN.read_text()))
    dominance_figure(args.out,args.dest)


if __name__=="__main__":
    main()
