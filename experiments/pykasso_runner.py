"""Native pyKasso/AGD-HFM worker; consumes the frozen physical grids without importing the graph solver."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout,redirect_stderr
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory,mkdtemp

import numpy as np
from pykasso.core.project import Project
from pykasso.model.sks import SKS
from metrics.record import measure

DESIGN=Path(__file__).resolve().parents[1]/"configs/generator_comparison.json"


class SharedMap(SKS):
    def _create_sim_dir(self):
        self.project._increment_n_simulations()
        self.simulation_path=self.project.core["paths"]["outputs_dir"]

    def _compute_cost_map(self):
        self.maps["cost"].append(self.shared)

    def _compute(self):
        self._compute_karst_network()


def initialize(out,scratch):
    global bank,axes,spacing,origin,shape,project,cfg
    os.chdir(mkdtemp(dir=scratch))
    cfg=json.loads(DESIGN.read_text())
    with np.load(out/"native_inputs.npz") as data:
        bank=dict(data)
    axes=[bank[k] for k in "xyz"]
    origin=np.array([x[0] for x in axes])
    shape=tuple(map(len,axes))
    spacing=np.array([x[1]-x[0] for x in axes])
    props={key:val for k,x in zip("xyz",axes) for key,val in [(k+"0",float(x[0])),("d"+k,float(x[1]-x[0])),("n"+k,len(x))]}
    project=Project(grid_parameters=props,project_location="sks",force=True)
    for k,x in zip("xyz",axes):
        np.testing.assert_array_equal(x,getattr(project.grid,k))


def points(anchors,seed):
    return dict(number=len(anchors),data=anchors.tolist(),shuffle=False,importance=[1]*len(anchors),
                subdomain="domain",geology=None,seed=seed)


def raster(raw,start,end):
    xyz=np.asarray(raw).T
    if xyz.ndim!=2 or xyz.shape[1]!=3 or len(xyz)<2 or not np.isfinite(xyz).all():
        raise ValueError("Malformed native geodesic")
    anchors=np.stack((start,end))
    def discrepancy(line):
        return abs((line[[0,-1]]-anchors)/spacing).max()
    if discrepancy(xyz[::-1])<discrepancy(xyz):
        xyz=xyz[::-1]
    delta=np.diff(xyz,axis=0)
    counts=np.maximum(1,np.ceil(np.linalg.norm(delta,axis=1)/cfg["native_resample_m"]).astype(int))
    dense=np.concatenate([a+np.arange(n)[:,None]*v/n for a,v,n in zip(xyz,delta,counts)]+[xyz[-1:]])
    ij=np.floor((dense-origin)/spacing+.5).astype(int)
    ij=ij[np.r_[True,np.any(np.diff(ij,axis=0)!=0,axis=1)]]
    if np.any(ij<0) or np.any(ij>=shape) or np.max(abs(np.diff(ij,axis=0)),initial=0)>1:
        raise ValueError("Native raster leaves graph or skips neighbour")
    return xyz.tolist(),np.ravel_multi_index(ij.T,shape).tolist(),float(discrepancy(xyz))


def compute(job):
    key,seed=job["model"],job["seed"]
    ends=job["ends"]
    ij=np.array(np.unravel_index(ends,shape)).T
    anchors=origin+spacing*ij
    cost=bank[key+"_"+str(seed)]
    assert sha256(cost.tobytes()).hexdigest()==job["sha256"]
    prog=SharedMap(project)
    prog.shared=cost
    state=dict(sks=dict(seed=seed,algorithm=cfg["pykasso_algorithm"],costs=dict(conduits=.1)),
               geology=dict(data=bank[key].copy(),axis="z",model={0:False}),
               domain=dict(delimitation=None,topography=None,bedrock=None,water_table=None),
               inlets=points(anchors[:-1],seed),outlets=points(anchors[-1:],seed),
               faults={},fractures={},verbosity=dict(logging=0,agd=0))
    with measure() as resources:
        prog.generate(state)
    if not prog.domain.data_volume.astype(bool).all() or len(prog.maps["cost"])!=2 or not all(np.array_equal(cost,c) for c in prog.maps["cost"]):
        raise ValueError("Input domain or scalar maps differ")
    raw,lines,errors,corridors,values,reciprocal=[],[],[],[],[],[]
    for j in range(2):
        assert prog.iterations.loc[j,"inlets"]==[j]
        geodesic,=prog.vectors["geodesics"][j]
        physical,line,error=raster(geodesic,anchors[j],anchors[-1])
        if error>cfg["endpoint_tolerance_cells"] or (line[0],line[-1])!=(ends[j],ends[-1]):
            raise ValueError(f"Unmatched endpoints: {error:.4g} cells")
        raw.append(physical);lines.append(line);errors.append(error)
        backward=prog.maps["time"][j]
        fm=prog.fmm["fastMarching"]
        fm["seeds"]=[tuple(anchors[j])]
        fm["tips"]=[tuple(anchors[-1])]
        forward=fm.Run()["values"]
        x=float(backward[tuple(ij[j])]);y=float(forward[tuple(ij[-1])])
        assert x>0 and y>0 and np.isfinite(x+y)
        values.append(x);reciprocal.append(abs(x-y)/max(x,y))
        corridors.append([np.packbits((forward+backward<=(1+eps)*max(x,y)+1e-9).ravel()).tobytes().hex()
                          for eps in cfg["near_optimal"]])
    return dict(task=job["task"],status="ok",**resources,paths=lines,raw=raw,corridors=corridors,
                travel_times=values,reciprocity=reciprocal,endpoint_error=max(errors),cost_sha256=job["sha256"])


def worker(job):
    with open(os.devnull,"w") as sink,redirect_stdout(sink),redirect_stderr(sink):
        try:
            return compute(job)
        except Exception as exc:
            return dict(task=job["task"],status="failed",error=repr(exc))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--timing",action="store_true",help="Measure the balanced panel in a single isolated worker")
    args=p.parse_args()
    out=args.out.resolve()
    jobs=json.loads((out/"native_jobs.json").read_text())
    if args.timing:
        cfg=json.loads(DESIGN.read_text())
        # Public job-to-design keys are emitted by the common input builder.
        selected=json.loads((out/"native_timing_jobs.json").read_text())
        by_task={j["task"]:j for j in jobs}
        panel=[]
        with TemporaryDirectory() as tmp,ProcessPoolExecutor(1,initializer=initialize,initargs=(out,tmp)) as pool:
            for rep in range(cfg["efficiency_repeats"]):
                cases=selected[rep:]+selected[:rep]
                for key,row in zip(cases,pool.map(worker,[by_task[k["task"]] for k in cases])):
                    if row["status"]!="ok": raise RuntimeError(row["error"])
                    panel.append(key|{"repeat":rep,"runtime":row["runtime"],"peak_memory":row["peak_memory"]})
        with (out/"native_timing.csv").open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=panel[0]);writer.writeheader();writer.writerows(panel)
        return
    if args.smoke:
        jobs=jobs[:1]
    with TemporaryDirectory() as tmp,ProcessPoolExecutor(args.workers,initializer=initialize,initargs=(out,tmp)) as pool:
        rows=list(pool.map(worker,jobs,chunksize=3))
    failures=[r for r in rows if r["status"]!="ok"]
    print(len(rows),"cases,",len(failures),"failures",failures[:2],flush=True)
    if args.smoke:
        if failures: raise RuntimeError("Native smoke failed")
        return
    with gzip.open(out/"native_paths.json.gz","wt",encoding="utf8") as file:
        json.dump(rows,file,separators=(",",":"))
    (out/"native_versions.json").write_text(json.dumps({k:version(k) for k in ["pykasso","agd","numpy"]},indent=2))
    if failures:
        raise RuntimeError("Incomplete native panel")


if __name__=="__main__":
    main()
