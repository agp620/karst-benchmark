"""Propagate GemPy reconstructions through the paired endpoint and numerical experiments."""
import argparse
from functools import lru_cache
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import pandas as pd
import psutil

from costfields.cost_model import CostField
from costfields.planar_integration import evaluate
from costfields.continuous_terms import certify_floor,noise_average
from costfields.horizon_integration import weak_lengths
from experiments.connectivity import grids
from experiments.uncertainty_propagation import CONFIGURATIONS,mapped_from_labels,peak_bytes,signature
from experiments.geological_bias import quadrature_noise
from experiments.geological_reconstruction import OUT,designs
from geology.synthetic_models import load_models
from geology.perturbations import weak_nodes,HORIZON_ATOL
from geology.reconstruction import HorizonGrid
from metrics.spatial_distances import Supports,distances
from reference.planar_paths import exact_edges
from reference.horizon_graph import HeapRouter,clip_horizons


class NetworkSet:
    def __init__(self,grid,ref,order,rock,noise,params):
        self.grid=grid
        self.weights={}
        self.heaps={}
        self.cache={}
        self.scoring={}
        for seed,terms in noise.items():
            for rule in ("R0d","R4","Rref"):
                length=ref.length if rule=="Rref" else grid.length
                self.weights[seed,rule]=length*(params["carbonate"]+terms[rule])+(params["weak"]-params["carbonate"])*rock[rule]
            self.heaps[seed]=HeapRouter(ref,self.weights[seed,"Rref"])
            self.scoring[seed]=self.weights[seed,"Rref"][order]

    def solve(self,ends,seed,rule):
        key=(ends,seed,rule)
        if key not in self.cache:
            start=perf_counter()
            if rule=="Rref":
                pair=[self.heaps[seed].route(i,ends[-1]) for i in ends[:-1]]
            else:
                pair=[self.grid.route(self.weights[seed,rule],i,ends[-1]) for i in ends[:-1]]
            lines=[line for line,_ in pair]
            self.cache[key]=(signature(lines),lines,sum(v for _,v in pair),perf_counter()-start,peak_bytes(psutil.Process()))
        return self.cache[key]


def run(out):
    cfg,prior=designs()
    geo,models=load_models()
    params=geo["cost"]
    grid,ref,order=grids(tuple(map(tuple,prior["bounds_m"])),tuple(prior["core_step_m"]),0,26)
    support=Supports(grid,prior["bounds_m"],prior["buffer_radius_m"],prior["buffer_sample_step_m"],prior["p90_step_m"])
    noise={}
    for seed in cfg["field_seeds"]:
        field=CostField(models["S2"],params|{"seed":seed})
        certify_floor(field,prior["bounds_m"])
        ns=field.noise(grid.xyz)
        noise[seed]={"R0d":(ns[grid.left]+ns[grid.right])*params["sigma"]/2,
                     "R4":noise_average(field,grid.a,grid.b)*params["sigma"],
                     "Rref":quadrature_noise(field,ref,8)*params["sigma"]}
        np.testing.assert_allclose(noise[seed]["R4"],noise[seed]["Rref"][order],atol=1e-12,rtol=0)

    def rocks(labels,production,independent):
        np.testing.assert_allclose(production,independent[order],atol=1e-7,rtol=0)
        return dict(R0d=grid.length*(labels[grid.left].astype(float)+labels[grid.right])/2,
                    R4=production,Rref=independent)
    records=[]
    terminals=[]
    archive={}
    def remember(path,lines):
        if path not in archive:
            archive[path]=[line.tolist() for line in lines]
    @lru_cache(maxsize=512)
    def shape(path):
        return support.describe([np.asarray(line) for line in archive[path]])
    @lru_cache(maxsize=2048)
    def compare(a,b):
        return distances(shape(a),shape(b)) if a!=b else (0.,0.,0.)
    layout="x".join(map(str,prior["core_step_m"]))+"_p0_n26"
    geology=pd.read_csv(out/"geology.csv")
    with np.load(out/"horizons.npz") as surfaces:
        for name,panel in geology.groupby("geometry_id",sort=False):
            m=models[name]
            labels=weak_nodes(m,grid.xyz)
            independent=exact_edges(geo["models"][name],m.anchor,ref.a,ref.b,horizon_atol=HORIZON_ATOL)[0]
            truth_weak=independent[order]
            truth=NetworkSet(grid,ref,order,rocks(labels,evaluate(m,grid.a,grid.b,horizon_atol=HORIZON_ATOL)[0],independent),noise,params)
            for row in panel.itertuples():
                base,top=surfaces[row.fit_id]
                disk=(row.window_x,row.window_y,row.window_radius) if row.window_radius>0 else None
                fit=HorizonGrid(grid.axes[:2],base,top,disk,name=="S2" and row.concept=="omitted")
                pred=fit.weak(grid.xyz)
                rock=rocks(pred,weak_lengths(fit,grid.a,grid.b),clip_horizons(fit,ref.a,ref.b))
                reconstructed=NetworkSet(grid,ref,order,rock,noise,params)
                edge_error=np.max(abs(rock["R4"]-rock["Rref"][order]))
                for group,design in prior["groups"].items():
                    sites=np.array(design["sites"])
                    fixed=mapped_from_labels(grid,labels,sites,prior)
                    mapped=mapped_from_labels(grid,pred,sites,prior)
                    movement=np.linalg.norm(grid.xyz[list(fixed)]-grid.xyz[list(mapped)],axis=1)
                    key=dict(fit_id=row.fit_id,geometry_id=name,concept_id=row.concept,perturbation_id=row.fit_id,
                             grid_id=layout,scenario=row.scenario,holes=row.holes,observation_seed=row.observation_seed,
                             layout=row.layout,endpoint_id=group)
                    for j,(old,new) in enumerate(zip(fixed,mapped)):
                        terminals.append(key|dict(site=j,base_node=old,mapped_node=new,displacement_m=movement[j]))
                    for seed in cfg["field_seeds"]:
                        reference=truth.solve(fixed,seed,"Rref")
                        remember(*reference[:2])
                        for rule in ("Rref","R0d","R4"):
                            baseline=truth.solve(fixed,seed,rule)
                            remember(*baseline[:2])
                            for configuration,g,e in CONFIGURATIONS:
                                active=reconstructed if g else truth
                                ends=mapped if e else fixed
                                path,lines,cost,runtime,peak=active.solve(ends,seed,rule)
                                remember(path,lines)
                                optimum=truth.solve(ends,seed,"Rref")[2]
                                score=sum(truth.scoring[seed][grid.edge_ids(line)].sum() for line in lines)
                                regret=score/optimum-1
                                if regret< -cfg["comparison_atol"]:
                                    raise ValueError("Path better than independent reference optimum")
                                node,buf,p90=compare(path,baseline[0])
                                node_true,buf_true,dist_true=compare(path,reference[0])
                                network=shape(path)
                                ids=network["ids"]
                                weak=rock["Rref"][order] if g else truth_weak
                                records.append(key|dict(field_seed=seed,routing_rule=rule,configuration=configuration,
                                     max_move_m=movement.max(),connected=True,path_id=path,path_cost=cost,
                                     network_length=network["length"],shared_fraction=network["shared"],weak_length=weak[ids].sum(),
                                     truth_weak_m=truth_weak[ids].sum(),reference_cost=score,reference_optimum=optimum,
                                     regret=regret,node_distance=node,buffer_distance=buf,p90_m=p90,
                                     true_node_distance=node_true,true_buffer_distance=buf_true,true_p90_m=dist_true,
                                     max_edge_audit_m=edge_error,runtime=runtime,peak_memory=peak))
            print(name,len(records),flush=True)
    with TemporaryDirectory(dir=out) as temp:
        stage=Path(temp)
        pd.DataFrame(records).to_csv(stage/"records.csv",index=False)
        pd.DataFrame(terminals).to_csv(stage/"terminals.csv",index=False)
        with gzip.open(stage/"paths.json.gz","wt",encoding="utf8") as f:
            json.dump(archive,f,separators=(",",":"))
        for file in stage.iterdir():
            file.replace(out/file.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
