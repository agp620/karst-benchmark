"""Replay both generators in a fresh output directory and audit common-grid evidence."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from analysis.generator_comparison import KEY
from costfields.cost_model import CostField
from experiments.connectivity import grids
from experiments.geological_bias import quadrature_noise
from experiments.comparison_design import DESIGN, OUT, ROOT, setup
from reference.folded_intersections import lengths


def zipped(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return json.load(stream)


def audit(out):
    cfg,geo,grid,models,_,jobs=setup()
    r=pd.read_csv(out/"records.csv")
    c=pd.read_csv(out/"corridors.csv")
    q=pd.read_csv(out/"quartets.csv")
    assert len(r)==4320 and len(c)==12960 and len(q)==5400
    assert not r.duplicated(KEY+["configuration","routing_rule"]).any()
    design=r[KEY].drop_duplicates()
    assert (design.geometry_id=="S5").sum()==36 and len(design)==180
    assert r.connected.all() and r.graph_regret.min()>-1e-9
    assert r.query("routing_rule=='R4'").graph_regret.abs().max()<1e-9
    np.testing.assert_allclose(q.field+q.mapping+q.interaction,q.joint,atol=1e-9)
    np.testing.assert_allclose(q[~q.moved].mapping,0,atol=1e-9)
    np.testing.assert_allclose(q.query("routing_rule=='M0'").field,0,atol=1e-9)
    lines=zipped(out/"paths.json.gz")
    native=zipped(out/"native_paths.json.gz")
    manifest={j["task"]:j for j in json.loads((out/"native_jobs.json").read_text())}
    assert len(native)==len(manifest)==408 and len({v["task"] for v in native})==408
    with np.load(out/"native_inputs.npz") as inputs:
        for entry in native:
            desc=manifest[entry["task"]]
            assert entry["status"]=="ok" and desc["sha256"]==entry["cost_sha256"]
            cost=inputs[desc["model"]+"_"+str(desc["seed"])]
            assert hashlib.sha256(cost.tobytes()).hexdigest()==entry["cost_sha256"] and cost.min()>0
            for i,(raw,raster) in enumerate(zip(entry["raw"],entry["paths"])):
                expected=[desc["ends"][i],desc["ends"][-1]]
                assert [raster[0],raster[-1]]==expected
                np.testing.assert_allclose(np.array(raw)[[0,-1]],grid.xyz[expected],atol=1e-7,rtol=0)
                assert len(grid.edge_ids(np.array(raster)))==len(raster)-1
    with np.load(out/"corridor_masks.npz") as archive:
        size=len(grid.xyz)
        packed=archive["masks"]
        assert packed.shape[:2]==(408*6,3)
        masks={key:np.unpackbits(arr,count=size,axis=-1).astype(bool)
               for key,arr in zip(zip(archive["tasks"],archive["rules"]),packed)}
        for arr in masks.values():
            assert np.all(~arr[:-1]|arr[1:])
        baseline=r.query("configuration=='C00' and routing_rule=='R4'").set_index(KEY).task.to_dict()
        for row in c.itertuples():
            ix=cfg["near_optimal"].index(row.epsilon)
            mask=masks[row.task,row.routing_rule][ix]
            ref=masks[row.task,"Rref"][ix]
            old=masks[baseline[tuple(getattr(row,k) for k in KEY)],row.routing_rule][ix]
            assert mask.sum()==row.eligible_nodes and ref.sum()==row.ref_nodes
            for other,observed in [(ref,row.reference_overlap),(old,row.baseline_overlap)]:
                assert abs((mask&other).sum()/(mask|other).sum()-observed)<1e-12
    _,ref,order=grids(tuple(map(tuple,cfg["bounds_m"])),tuple(cfg["step_m"]),0,26)
    p=geo["cost"]
    rows=r.drop_duplicates(["task","routing_rule"])
    max_error=0.
    for name,model in models.items():
        weak,_=lengths(model,ref.a,ref.b,cfg["reference_fraction_tol"])
        for seed,g in rows[rows.model==name].groupby("field_seed"):
            f=CostField(model,p|{"seed":int(seed)})
            weights=(ref.length*(p["carbonate"]+p["sigma"]*quadrature_noise(f,ref,8))+(p["weak"]-p["carbonate"])*weak)[order]
            for row in g.itertuples():
                routes=lines[row.path_id]
                value=sum(weights[grid.edge_ids(np.asarray(line))].sum() for line in routes)
                max_error=max(max_error,abs(value-row.reference_cost))
    assert max_error<1e-7
    return dict(quartets=180,controls=144,holdout=36,native_inputs=len(native),records=len(r),corridor_rows=len(c),
                masks=len(masks)*3,max_reference_repricing_error=max_error,
                max_endpoint_error_cells=max(v["endpoint_error"] for v in native),
                max_edge_error_m=pd.read_csv(out/"edge_audit.csv").max_error_m.max())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-python",required=True,type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    env=os.environ|dict(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    with TemporaryDirectory() as temp:
        fresh=Path(temp)
        def run(exe,module,*extra):
            subprocess.run([str(exe),"-B","-m",module,"--out",str(fresh),*extra],cwd=ROOT,env=env,check=True)
        run(sys.executable,"experiments.comparison_design")
        run(args.native_python,"experiments.pykasso_runner","--workers",str(args.workers))
        run(sys.executable,"experiments.generator_comparison")
        run(sys.executable,"analysis.generator_comparison")
        for name in ["records","corridors","quartets","generator_agreement","edge_audit"]:
            def read(folder):
                return pd.read_csv(folder/(name+".csv")).drop(columns=["runtime","peak_memory"],errors="ignore")
            pd.testing.assert_frame_equal(read(OUT),read(fresh),check_exact=True)
        assert zipped(OUT/"paths.json.gz")==zipped(fresh/"paths.json.gz")
        for source,copy in zip(zipped(OUT/"native_paths.json.gz"),zipped(fresh/"native_paths.json.gz"),strict=True):
            for row in (source,copy):
                row.pop("runtime");row.pop("peak_memory")
            assert source==copy
        for name in ["native_inputs.npz","corridor_masks.npz"]:
            with np.load(OUT/name) as a,np.load(fresh/name) as b:
                assert set(a.files)==set(b.files)
                for key in a.files: np.testing.assert_array_equal(a[key],b[key])
        report=audit(fresh)
    e=pd.read_csv(OUT/"routing_performance.csv")
    assert len(e)==315 and not e.duplicated(["geometry_id","endpoint_id","rule","repeat"]).any()
    assert (e.runtime>0).all() and (e.peak_memory>0).all()
    pair=e.pivot(index=["geometry_id","endpoint_id","repeat"],columns="rule",values="own_cost")
    np.testing.assert_allclose(pair["R4-screen"],pair["R4-full"],atol=1e-8,rtol=1e-11)
    h=e[e.rule=="R4-screen"]
    np.testing.assert_allclose(h.edge_queries/h.edges+h.pruning_ratio,1)
    assert h.regret.abs().max()<1e-9
    sources=[DESIGN,*(ROOT/p for p in ["configs/synthetic_geology.json","configs/uncertainty_propagation.json","costfields/folded_integration.py",
        "reference/folded_intersections.py","experiments/comparison_design.py","experiments/pykasso_runner.py",
        "experiments/generator_comparison.py","experiments/routing_efficiency.py","analysis/generator_comparison.py"])]
    report.update(clean_output_replay=True,efficiency_records=len(e),matched_screen_full=len(pair),
                  max_screen_full_cost_difference=float((pair["R4-screen"]-pair["R4-full"]).abs().max()),
                  source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    target=ROOT/"results/verification/generator_comparison.json"
    target.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(target,flush=True)


if __name__=="__main__":
    main()
