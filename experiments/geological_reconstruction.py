"""Fit GemPy to nested virtual observations and score on independent analytic geology."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.ndimage import label
from geology.synthetic_models import CONFIG,load_models
from geology.reconstruction import HorizonGrid,fit_contacts,fit_window,observations,true_heights
from routing.lattice import Lattice

ROOT=CONFIG.parents[1]
DESIGN=CONFIG.parent/"geological_reconstruction.json"
OUT=ROOT/"results/geological_reconstruction"


def designs():
    return json.loads(DESIGN.read_text()),json.loads((CONFIG.parent/"uncertainty_propagation.json").read_text())


def score(model,fit,bounds,step):
    axes=[np.arange(lo+s/2,hi,s) for (lo,hi),s in zip(bounds,step)]
    xy=np.stack(np.meshgrid(*axes[:2],indexing="ij"),axis=-1)
    xyz=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
    target=model.weak(xyz)
    pred=fit.weak(xyz)
    tp=np.count_nonzero(target&pred)
    tn=np.count_nonzero(~target&~pred)
    mismatch=np.count_nonzero(target!=pred)
    base,top=true_heights(model,xy)
    actual=model.weak(np.concatenate([xy,((top+base)/2)[...,None]],axis=-1))
    present=fit.bed_present(xy)
    low,high=fit.horizons(xy)
    common=actual&present
    true_thick=actual*(top-base)
    thick=present*(high-low)
    is_window=bool(model.beds[0].windows)
    area=step[0]*step[1]
    return dict(voxels=target.size,validation_columns=actual.size,true_bed_columns=int(actual.sum()),
                paired_bed_columns=int(common.sum()),false_bed_columns=int((present&~actual).sum()),
                missed_bed_columns=int((actual&~present).sum()),tp=tp,tn=tn,fp=np.count_nonzero(~target&pred),
                fn=np.count_nonzero(target&~pred),voxel_accuracy=(tp+tn)/target.size,
                macro_f1=.5*(2*tp/(2*tp+mismatch)+2*tn/(2*tn+mismatch)),
                weak_recall=tp/target.sum(),interface_mae_m=(abs(low-base)+abs(high-top))[common].mean()/2 if common.any() else np.nan,
                thickness_mae_m=np.abs(thick-true_thick).mean(),thickness_bias_m=(thick-true_thick).mean(),
                truth_window_area_m2=(~actual).sum()*area if is_window else np.nan,
                window_area_m2=(~present).sum()*area if is_window else np.nan,
                window_area_error_m2=((~present).sum()-(~actual).sum())*area if is_window else np.nan,
                window_symmetric_difference_m2=(actual!=present).sum()*area if is_window else np.nan,
                truth_host_components=label(~target)[1],host_components=label(~pred)[1],
                host_component_delta=label(~pred)[1]-label(~target)[1],
                truth_weak_components=label(target)[1],weak_components=label(pred)[1])


def run(out):
    cfg,prior=designs()
    geo,models=load_models()
    grid=Lattice(prior["bounds_m"],prior["core_step_m"])
    surfaces={}
    logs=[]
    results=[]
    versions={p:version(p) for p in ["gempy","gempy_engine"]}
    for name in cfg["models"]:
        model=models[name]
        for layout in cfg["layouts"]:
            for seed in cfg["observation_seeds"]:
                data=observations(model,prior,cfg,layout,seed)
                logs.append(data.assign(geometry_id=name,layout=layout,observation_seed=seed))
                for count in cfg["counts"]:
                    obs=data[data["rank"]<=count]
                    digest=hashlib.sha256(obs.to_csv(index=False).encode()).hexdigest()
                    key=f"{name}_{layout}_{seed}_{count}"
                    base,top,multi=fit_contacts(obs,grid.axes[:2],cfg)
                    surfaces[key]=np.stack([base,top])
                    disk,no_bed=fit_window(obs) if name=="S3" else (None,0)
                    for concept in ("structured","omitted"):
                        fit=HorizonGrid(grid.axes[:2],base,top,disk if concept=="structured" else None,
                                        omitted=(name=="S2" and concept=="omitted"))
                        cx,cy,r=fit.disk if fit.disk else (np.nan,np.nan,0.)
                        q=dict(fit_id=key,geometry_id=name,layout=layout,observation_seed=seed,holes=count,
                               scenario="D"+str(cfg["counts"].index(count)+1),concept=concept,
                               observations_sha256=digest,picks=int((obs.kind=="contact").sum()),
                               attitudes=int((obs.kind=="attitude").sum()),absent_logs=no_bed,window_x=cx,window_y=cy,
                               window_radius=r,multiple_crossing_columns=multi,**versions)
                        results.append(q|score(model,fit,prior["bounds_m"],cfg["validation_cell_m"]))
                print(name,layout,seed,flush=True)
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage=Path(temp)
        pd.concat(logs,ignore_index=True).to_csv(stage/"observations.csv",index=False)
        pd.DataFrame(results).to_csv(stage/"geology.csv",index=False)
        np.savez_compressed(stage/"horizons.npz",**surfaces)
        for file in stage.iterdir():
            file.replace(out/file.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
