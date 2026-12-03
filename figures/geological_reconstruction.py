"""Figure 8 from reconstructed interfaces, withheld geology and common-reference losses."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd

from experiments.geological_reconstruction import OUT,designs
from geology.synthetic_models import load_models
from geology.reconstruction import true_heights
from routing.lattice import Lattice

DEST=Path(__file__).parent
COLORS={"S2":"#a25136","S3":"#226a79"}
MODEL_NAMES={"S2":"Dipping bed","S3":"Windowed bed"}


def figure(out,dest):
    cfg,prior=designs()
    name=cfg["layouts"][0]
    seed=cfg["observation_seeds"][0]
    grid=Lattice(prior["bounds_m"],prior["core_step_m"])
    _,models=load_models()
    geology=pd.read_csv(out/"geology.csv")
    scores=pd.read_csv(out/"model_response.csv").query("configuration=='C10'")
    obs=pd.read_csv(out/"observations.csv")
    ex=geology[(geology.layout==name)&(geology.observation_seed==seed)&(geology.concept=="structured")]
    fig,axes=plt.subplots(2,3,figsize=(13.0,7.3),layout="constrained")
    a,b,c,d,e,f=axes.flat
    window=models["S3"].beds[0].windows[0]
    a.add_patch(Circle((window.x_m,window.y_m),window.radius_m,facecolor="#e2eff0",edgecolor=COLORS["S3"],lw=1.5,label="Reference"))
    for count,style in [(4,"--"),(16,"-")]:
        row=ex.query("geometry_id=='S3' and holes==@count").iloc[0]
        a.add_patch(Circle((row.window_x,row.window_y),row.window_radius,fill=False,edgecolor="#343539",lw=1.2,
                           ls=style,label=f"{count} holes"))
    holes=obs[(obs.geometry_id=="S3")&(obs.layout==name)&(obs.observation_seed==seed)&(obs.source=="hole")&(obs.kind=="interval")]
    sites=holes.groupby("site")
    for _,h in sites:
        a.scatter(h.x.iloc[0],h.y.iloc[0],s=15,marker="o",edgecolor="#414449",lw=.7,
                  facecolor="#414449" if (h.unit=="weak").any() else "white",zorder=4)
    a.set(xlim=prior["bounds_m"][0],ylim=prior["bounds_m"][1],aspect="equal",xlabel="Easting (m)",ylabel="Northing (m)")
    a.legend(frameon=False,fontsize=8,ncol=3,loc="lower center",bbox_to_anchor=(.5,1.0))
    a.set_title("a   Window inferred from logged intervals",loc="left",pad=22)
    x=grid.axes[0]
    y=1000.
    iy=np.flatnonzero(grid.axes[1]==y).item()
    base,top=true_heights(models["S2"],np.c_[x,np.full(len(x),y)])
    b.fill_between(x,base,top,color="#ead0bf",label="Reference bed")
    with np.load(out/"horizons.npz") as archive:
        for count,style in [(4,"--"),(16,"-")]:
            key=ex.query("geometry_id=='S2' and holes==@count").fit_id.item()
            lower,upper=archive[key]
            b.plot(x,lower[:,iy],ls=style,lw=1.2,c=COLORS["S2"],label=f"{count} holes")
            b.plot(x,upper[:,iy],ls=style,lw=1.2,c=COLORS["S2"])
    b.set(xlabel="Easting (m)",ylabel="Elevation (m)")
    b.set_title("b   Dipping bed at northing 1,000 m",loc="left")
    b.legend(frameon=False,fontsize=8)
    for m,color in COLORS.items():
        sub=scores[(scores.geometry_id==m)&(scores.concept_id=="structured")]
        for _,line in sub.groupby(["layout","observation_seed"]):
            l=line.sort_values("holes")
            c.plot(l.holes,l.interface_mae_m,color=color,lw=.75,alpha=.3)
        avg=sub.groupby("holes").interface_mae_m.median()
        c.plot(avg.index,avg.values,"o-",c=color,lw=1.7,ms=4,label=MODEL_NAMES[m])
        for concept,style in [("structured","-"),("omitted","--")]:
            line=scores[(scores.geometry_id==m)&(scores.concept_id==concept)].groupby("holes").regret_mean.median()
            d.plot(line.index,100*line.values,marker="o",ls=style,color=color,ms=4,
                   label=f"{m}, "+("structure retained" if concept=="structured" else "structure omitted"))
    for ax in (c,d):
        ax.set(xticks=[4,8,16],xlabel="Number of boreholes")
        ax.legend(frameon=False,fontsize=8,loc="upper right" if ax is c else "center left",
                  bbox_to_anchor=(1.,1.) if ax is c else (.02,.66))
    c.set_ylabel("Withheld interface MAE (m)")
    c.set_title("c   Interface error by sampling density",loc="left")
    d.set_ylabel("Mean reference regret per model (%)")
    d.set_title("d   Regret at fixed reference terminals",loc="left")
    for ax,m,metric,scale,xlabel in [(e,"S2","thickness_mae_m",1,"Vertical thickness MAE (m)"),
                              (f,"S3","window_symmetric_difference_m2",1e-4,"Area of window-footprint mismatch (ha)")]:
        sub=scores[(scores.geometry_id==m)&(scores.concept_id=="structured")]
        for layout,marker,fill in [("balanced","o",COLORS[m]),("west","s","white")]:
            part=sub[sub.layout==layout]
            ax.scatter(scale*part[metric],100*part.regret_mean,marker=marker,s=34,facecolors=fill,
                       edgecolors=COLORS[m],linewidths=1.1,label=layout.capitalize())
        ax.set(xlabel=xlabel,ylabel="Mean reference regret per model (%)")
        ax.legend(frameon=False,fontsize=8)
    e.set_title("e   Thickness and reference regret in S2",loc="left")
    f.set_title("f   Window geometry and regret in S3",loc="left")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/"figure8_observations_reconstruction_networks.pdf")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--dest",type=Path,default=DEST)
    args=parser.parse_args()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.titlesize":10,"pdf.fonttype":42})
    figure(args.out,args.dest)
