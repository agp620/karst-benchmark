"""Build Figure 2 and the reference-validation table from reference validation results and the frozen geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from costfields.planar_integration import evaluate
from experiments.reference_validation import OUT, DESIGN
from geology.synthetic_models import load_models

TEAL, RUST, GRAY = "#116f76","#b25a28","#465862"


def build(data_dir, dest):
    dest.mkdir(parents=True,exist_ok=True)
    design=json.loads(DESIGN.read_text())
    _,models=load_models()
    paths=json.loads((data_dir/"paths.json").read_text())
    continuous=pd.read_csv(data_dir/"continuous.csv")
    edges=pd.read_csv(data_dir/"edges.csv")
    probes=pd.read_csv(data_dir/"probes.csv")
    graphs=pd.read_csv(data_dir/"graphs.csv")
    def record(case,rule="R4"):
        return next(p for p in paths if p["case"]==case and p["rule"]==rule and p["grid"]=="50x50x25")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.titlelocation":"left"})
    fig,axs=plt.subplots(2,2,figsize=(10,7.3),layout="constrained")
    ax=axs[0,0]
    model=models["S1"]
    center=np.asarray(model.anchor,dtype=float)
    start=center-[0,0,50]
    distances=np.linspace(0,100,201)
    a=np.tile(start,(len(distances),1)); b=a.copy(); b[:,2]+=distances
    weak,_=evaluate(model,a,b)
    c0,cw=(design["materials"][k] for k in ("carbonate","weak"))
    cost=distances*c0+(cw-c0)*weak
    half=model.beds[0].thickness_m/2
    ax.axvspan(50-half,50+half,color="#f1d9bb",label="Barrier bed")
    ax.plot(distances,cost,color=TEAL,lw=2,label="Integrated")
    ax.plot(distances,distances*c0,color=GRAY,ls="--",label="Endpoint average")
    ax.set(xlabel="Distance along vertical edge (m)",ylabel="Cumulative cost",title="a   Cost along a 100 m edge")
    ax.legend(frameon=False,fontsize=8)

    ax=axs[0,1]; row=record("S1_cross")
    ax.axhspan(center[2]-half,center[2]+half,color="#f1d9bb")
    for field,color,style,label in [("selected",GRAY,"o-","Grid path, 50 m"),("continuous",TEAL,".-","Continuous optimum")]:
        pts=np.asarray(row[field])
        ax.plot(pts[:,0]/1000,pts[:,2],style,color=color,lw=1.7,ms=4,label=label)
    ax.set(xlabel="Easting (km)",ylabel="Elevation (m)",title="b   Refraction across a horizontal bed")
    ax.legend(frameon=False,fontsize=8)

    ax=axs[1,0]; case=next(c for c in design["cases"] if c["id"]=="S3_narrow")
    x,y,r=case["window"]
    ax.set_facecolor("#f5e7d4")
    ax.add_patch(Circle((x,y),r,facecolor="white",edgecolor=TEAL,lw=2,label="Open window"))
    for step,marker,color,label in [(design["steps_m"][1],"+",TEAL,"50 m nodes"),(design["steps_m"][0],"s",GRAY,"100 m nodes")]:
        axes=[np.arange(lo,hi+ds/2,ds) for (lo,hi),ds in zip(design["bounds_m"][:2],step[:2])]
        xx,yy=np.meshgrid(*axes)
        ax.scatter(xx,yy,marker=marker,s=34,color=color,label=label)
    ax.set(xlim=(x-72,x+72),ylim=(y-60,y+60),aspect="equal",xlabel="Easting (m)",ylabel="Northing (m)",
           title="c   Sealed bed with a 10 m radius window")
    ax.legend(frameon=True,fontsize=7,loc="upper left",bbox_to_anchor=(1.0,1),borderaxespad=.5)
    ax=axs[1,1]
    display=["S0_axial","S0_oblique","S1_cross","S2_cross"]
    x=np.arange(len(display))
    for step,offset,color in [(100,-.18,GRAY),(50,.18,TEAL)]:
        vals=continuous.query("dx_m==@step").set_index("case").loc[display,"excess_pct"]
        ax.bar(x+offset,vals,width=.35,color=color,label=f"{step} m")
    ax.set(xticks=x,xticklabels=["S0 axial","S0 oblique","S1","S2"],ylabel="Cost above continuous optimum (%)",
           title="d   Spatial discretization error",ylim=(0,18))
    ax.legend(frameon=False,ncol=2,fontsize=8)
    for ax in axs.ravel():
        ax.tick_params(length=3)
    fig.savefig(dest/"figure2_reference_validation.pdf",dpi=220)
    plt.close(fig)

    worst=max(probes.error_m.max(),edges.max_weak_error_m.max())
    sealed=graphs[graphs.connected & graphs.routing_rule.str.endswith("_seal")]
    mismatch=int((graphs.connected != graphs.reference_connected).sum())
    rows = [
        ("Barrier intersection error (m)", len(probes), "probes plus all grid edges", worst, 0.05),
        ("Finite edge-cost error", edges.edges.sum(), "edge occurrences", edges.max_edge_cost_error.max(), 1e-7),
        ("Connectivity mismatches", len(graphs), "graph searches", mismatch, 0),
        ("Relative minimum-cost error", graphs.connected.sum(), "connected searches", graphs.relative_error.max(), 1e-8),
        ("Sealed-path length in barrier (m)", len(sealed), "sealed paths", sealed.weak_length.max(), 0),
    ]
    pd.DataFrame(rows, columns=["measure", "sample_size", "sample", "observed", "upper_limit"]).to_csv(
        dest / "table1_reference_validation.csv", index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=OUT)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent)
    args=parser.parse_args()
    build(args.data,args.out)
