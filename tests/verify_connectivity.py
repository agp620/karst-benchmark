"""Replay the full connectivity design and check all deterministic records and path hashes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from analysis.connectivity import rates
from experiments.connectivity import OUT,ROOT,DESIGN,RULES,design,geology,grids,terminals
from geology.synthetic_models import CONFIG,load_models
from costfields.planar_integration import evaluate,prices
from reference.planar_paths import exact_edges
from metrics.record import ID

def verify():
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    with TemporaryDirectory() as temp:
        for module in ("experiments.connectivity","analysis.connectivity"):
            subprocess.run([sys.executable,"-B","-m",module,"--out",temp],cwd=ROOT,env=env,check=True)
        for p in sorted(OUT.glob("*.csv")):
            ignored=["geometry_s","search_s","runtime","peak_memory","median_ms","median_price_ms","median_search_ms"]
            pair=[pd.read_csv(folder/p.name).drop(columns=ignored,errors="ignore") for folder in (OUT,Path(temp))]
            pd.testing.assert_frame_equal(*pair,check_exact=True)
    data=pd.read_csv(OUT/"records.csv")
    assert not data.duplicated(ID).any() and len(data)==7300
    assert data.groupby(["case","grid_id"]).size().eq(25).all()
    assert data.groupby(["case","grid_id","pi_c"]).routing_rule.nunique().eq(5).all()
    shared=data.groupby(["case","grid_id"])
    assert shared.edges.nunique().eq(1).all() and shared.nodes.nunique().eq(1).all()
    columns=["path_sha256","path_cost","weak_length","network_length"]
    assert data[data.connected][columns].notna().all().all() and data[~data.connected][columns].isna().all().all()
    assert data[data.connected & data.reference_connected].p90_m.notna().all()
    ref=data.query("sealed and routing_rule=='Rref'")
    assert not (ref.connected & ~ref.continuous_connected).any()
    sealed=data[data.sealed]
    exact=sealed.query("routing_rule=='R5' and connected")
    assert not exact.reference_invalid_path.any() and exact.weak_length.eq(0).all()
    by_rule={rule:rates(sealed[sealed.routing_rule==rule]) for rule in RULES}
    # Full central-gate ablation: separate the fault contact test from the
    # additional four transverse probes used in the published R5 design.
    cfg=json.loads(DESIGN.read_text())
    geocfg,models=load_models()
    lookup_ref=ref.set_index(["case","grid_id"]).connected
    central=[]
    for case,step,phase,k in design(cfg):
        grid,_,_=grids(tuple(map(tuple,cfg["bounds_m"])),tuple(step),phase,k)
        model,spec=geology(case,cfg,models,geocfg["models"])
        weak,permit=evaluate(model,grid.a,grid.b,cfg["subintervals"])
        expected,eligible=exact_edges(spec,model.anchor,grid.a,grid.b)
        weights=prices(grid.length,weak,permit,1,np.inf,True)
        np.testing.assert_array_equal(np.isfinite(weights),(expected==0)&eligible)
        ids,_=grid.route(weights,*terminals(grid,bool(model.faults)))
        key=f"{step[0]}x{step[2]}_p{phase}_n{k}"
        assert (ids is not None)==lookup_ref.at[(case["name"],key)]
        central.append(dict(case=case["name"],grid_id=key,connected=ids is not None,
                            closed_by_central_gate=int(((weak==0)&~permit).sum())))
    pd.DataFrame(central).to_csv(ROOT/"results/verification/connectivity_central_gate.csv",index=False)
    e=pd.read_csv(OUT/"edges.csv")
    assert e.query("routing_rule in ['R4','R5']").max_edge_error_m.max()<1e-8
    pie=pd.read_csv(OUT/"edge_span_bins.csv")
    assert pie.query("pi_e_upper==1").missed.sum()==0 and pie.missed.sum()>0
    support=pd.read_csv(OUT/"clearance_sensitivity.csv")
    assert not (support.query("support_m==0").connected!=support.query("support_m==0").reference_connected).any()
    group=support.sort_values("support_m").groupby(["case","grid_id"])
    assert group.connected.apply(lambda g:g.is_monotonic_decreasing).all()
    lookup=sealed.query("routing_rule=='R5'").set_index(["case","grid_id"]).connected
    standard=support.query("support_m==5").set_index(["case","grid_id"]).connected
    np.testing.assert_array_equal(lookup.loc[standard.index],standard)
    report=dict(status="passed",designs=shared.ngroups,records=len(data),sealed_graph_rates=by_rule,
                continuous_open=int(ref.continuous_connected.sum()),
                continuous_open_but_graph_closed=int((ref.continuous_connected&~ref.connected).sum()),
                max_integrated_edge_error_m=float(e.query("routing_rule=='R4'").max_edge_error_m.max()),
                conditional_phase_trials=int(pd.read_csv(OUT/"analytic_control.csv").phases.sum()),
                sensitivity_designs=group.ngroups,central_gate_verified=len(central),replay="all scientific columns, counts and path hashes match",
                config_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (DESIGN,CONFIG)})
    (ROOT/"results/verification/connectivity.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    return report

if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
