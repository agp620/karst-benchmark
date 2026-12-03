"""Frozen transfer design and shared inputs for the independent generator."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from costfields.cost_model import CostField
from experiments.uncertainty_propagation import CONFIGURATIONS,mapped_from_labels
from geology.synthetic_models import CONFIG,load_models
from geology.perturbations import weak_nodes
from routing.lattice import Lattice

ROOT=CONFIG.parents[1]
DESIGN=CONFIG.parent/"generator_comparison.json"
OUT=ROOT/"results/generator_comparison"


def setup():
    cfg=json.loads(DESIGN.read_text())
    prior=json.loads((CONFIG.parent/"uncertainty_propagation.json").read_text())
    geo,base=load_models()
    grid=Lattice(cfg["bounds_m"],cfg["step_m"])
    models={}
    for name in [*cfg["controls"],cfg["holdout"]]:
        m=base[name]
        models[name+"_base"]=m
        models[name+"_shift"]=replace(m,beds=tuple(replace(b,offset_m=b.offset_m+cfg["shift_m"]*m.normal[2]) for b in m.beds))
        bias=cfg["bias"][name]
        if bias in ("omit_bed","omit_lower_bed"):
            other=replace(m,beds=m.beds[1:])
        elif bias=="omit_window":
            other=replace(m,beds=(replace(m.beds[0],windows=()),))
        elif bias=="underthrow_25m":
            other=replace(m,faults=(replace(m.faults[0],throw_m=25),))
        else:
            raise ValueError(bias)
        models[name+"_bias"]=other
    labels={}
    jobs=[]
    for name,m in models.items():
        labels[name]=(weak_nodes(m,grid.xyz) if len(m.beds)==1 and m.fold is None else m.weak(grid.xyz))
    for name in [*cfg["controls"],cfg["holdout"]]:
        for arm in ("shift","bias"):
            altered=name+"_"+arm
            for group,desc in prior["groups"].items():
                sites=np.array(desc["sites"],dtype=float)
                sites[:,0]=1500+cfg["terminal_east_scale"]*(sites[:,0]-1500)
                ends=[mapped_from_labels(grid,labels[k],sites,prior) for k in [name+"_base",altered]]
                for seed in cfg["field_seeds"]:
                    for code,g,e in CONFIGURATIONS:
                        model=altered if g else name+"_base"
                        nodes=ends[e]
                        tag=model+"_"+str(seed)+"_"+"_".join(map(str,nodes))
                        jobs.append(dict(geometry_id=name,perturbation_id=arm,endpoint_id=group,field_seed=seed,
                                         configuration=code,model=model,ends=nodes,task=tag,moved=ends[0]!=ends[1]))
    return cfg,geo,grid,models,labels,jobs


def export_native(out):
    cfg,geo,grid,models,labels,jobs=setup()
    bank={axis:v for axis,v in zip("xyz",grid.axes)}
    for seed in cfg["field_seeds"]:
        p=geo["cost"]
        noise=p["sigma"]*CostField(models["S1_base"],p|{"seed":seed}).noise(grid.xyz)
        for name,weak in labels.items():
            bank[name+"_"+str(seed)]=(p["carbonate"]+(p["weak"]-p["carbonate"])*weak+noise).reshape(grid.shape)
    for name,weak in labels.items():
        bank[name]=(1+weak.astype(np.int16)).reshape(grid.shape)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"native_inputs.npz",**bank)
    unique={j["task"]:dict(task=j["task"],model=j["model"],seed=j["field_seed"],ends=j["ends"],
                            sha256=hashlib.sha256(bank[j["model"]+"_"+str(j["field_seed"])].tobytes()).hexdigest()) for j in jobs}
    (out/"native_jobs.json").write_text(json.dumps(list(unique.values()),separators=(",",":")),encoding="utf8")
    timing=[{k:j[k] for k in ("geometry_id","endpoint_id","task")} for j in jobs
            if j["configuration"]=="C00" and j["perturbation_id"]=="shift" and j["field_seed"]==cfg["field_seeds"][0]
            and j["endpoint_id"] in cfg["efficiency_groups"]]
    (out/"native_timing_jobs.json").write_text(json.dumps(timing,indent=2),encoding="utf8")
    print(len(jobs),len(unique),flush=True)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=OUT)
    export_native(p.parse_args().out)
