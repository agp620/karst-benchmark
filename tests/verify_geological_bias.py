"""Clean-process replay, independent path audit and completeness checks for geological bias."""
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

from analysis.geological_bias import KEY, METRICS, PAIR
from costfields.cost_model import CostField
from experiments.geological_bias import DESIGN, OUT, ROOT, designs, variants
from geology.synthetic_models import CONFIG
from geology.perturbations import HORIZON_ATOL
from metrics.record import COLUMNS, ID
from reference.planar_paths import exact_edges
from routing.lattice import Lattice


def replay():
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    files=["records","routes","terminals","exposure","edge_audit","decomposition","corrections","correction_counts","geological_exposure"]
    with TemporaryDirectory() as temp:
        for module in ["experiments.geological_bias","analysis.geological_bias"]:
            subprocess.run([sys.executable,"-B","-m",module,"--out",temp],cwd=ROOT,env=env,check=True)
        for name in files:
            for folder in [OUT,Path(temp)]:
                assert (folder/(name+".csv")).exists()
            a,b=[pd.read_csv(folder/(name+".csv")).drop(columns=["runtime","peak_memory"],errors="ignore")
                 for folder in [OUT,Path(temp)]]
            pd.testing.assert_frame_equal(a,b,check_exact=True)
        with gzip.open(OUT/"paths.json.gz","rb") as a,gzip.open(Path(temp)/"paths.json.gz","rb") as b:
            assert a.read()==b.read()
    return len(files)


def audit_paths(r, routes, terminals, cfg, prior):
    params,models,specs=variants(cfg)
    grid=Lattice(prior["bounds_m"],prior["core_step_m"])
    with gzip.open(OUT/"paths.json.gz","rt") as f:
        paths=json.load(f)
    for key,pair in paths.items():
        assert hashlib.sha256(json.dumps(pair,separators=(",",":")).encode()).hexdigest()==key
    terminals=terminals.set_index(["variant","endpoint_id","site"])
    models_used=sorted(set(r.model))
    length={}
    gate={}
    for name in models_used:
        length[name],gate[name]=exact_edges(specs[name],models[name].anchor,grid.a,grid.b,horizon_atol=HORIZON_ATOL)
    nodes,w=np.polynomial.legendre.leggauss(12)
    homogeneous={}
    for seed in prior["seeds"]:
        field=CostField(models["S0"],params|{"seed":seed})
        mean=sum(weight/2*field(grid.a+(grid.b-grid.a)*(1+node)/2,"L1") for node,weight in zip(nodes,w))
        homogeneous[seed]=mean*grid.length
    truth_totals={}
    model_totals={}
    max_error=0.
    def reprice(row,line,name):
        ix=grid.edge_ids(np.array(line))
        weak=length[name][ix]
        if ((weak==0)&~gate[name][ix]).any() or (row.regime=="sealed" and (weak>0).any()):
            return np.nan
        return homogeneous[row.field_seed][ix].sum()+(params["weak"]-params["carbonate"])*weak.sum()
    for row in routes.itertuples():
        key=tuple(getattr(row,k) for k in KEY+["geology","routing_rule"])
        line=paths[row.path_id][row.inlet]
        tc=mc=np.nan
        if line is not None:
            assert line[0]==row.start==terminals.at[(row.variant,row.endpoint_id,row.inlet),"node"]
            assert line[-1]==row.outlet==terminals.at[(row.variant,row.endpoint_id,2),"node"]
            tc,mc=(reprice(row,line,g) for g in (row.truth,row.model))
        assert row.connected==(line is not None)
        assert row.reference_invalid==(line is not None and not np.isfinite(tc))
        np.testing.assert_allclose(tc,row.reference_cost,rtol=1e-12,atol=1e-8,equal_nan=True)
        if np.isfinite(tc):
            max_error=max(max_error,abs(tc-row.reference_cost))
            assert row.reference_connected and tc>=row.reference_optimum-1e-8
        truth_totals[key]=truth_totals.get(key,0.)+tc
        model_totals[key]=model_totals.get(key,0.)+mc
    for row in r.itertuples():
        key=tuple(getattr(row,k) for k in KEY+["geology","routing_rule"])
        t,m=truth_totals[key],model_totals[key]
        np.testing.assert_allclose([row.reference_cost,row.model_reference_cost],[t,m],rtol=1e-12,atol=1e-8,equal_nan=True)
        assert bool(np.isfinite(t))==row.reference_feasible
        if np.isfinite(t):
            np.testing.assert_allclose(row.regret,t/row.reference_optimum-1,atol=1e-10)
            assert row.regret>=-cfg["comparison_atol"]
        else:
            assert np.isnan(row.regret)
    return len(paths),max_error


def verify():
    nfiles=replay()
    cfg,prior=designs()
    r=pd.read_csv(OUT/"records.csv")
    routes=pd.read_csv(OUT/"routes.csv")
    terminals=pd.read_csv(OUT/"terminals.csv")
    d=pd.read_csv(OUT/"decomposition.csv")
    loc=pd.read_csv(OUT/"geological_exposure.csv")
    assert len(r)==1728 and not r.duplicated(KEY+["geology","routing_rule"]).any()
    assert set(COLUMNS)<=set(r.columns) and not r.duplicated(ID+["regime"]).any()
    assert (r.runtime>0).all() and (r.peak_memory>0).all()
    assert r.groupby(KEY).size().eq(8).all() and len(r[PAIR].drop_duplicates())==108
    assert len(r.query("regime=='finite' and routing_rule in ['Rref','R0d']"))==432
    assert len(routes)==2*len(r) and len(terminals)==6*6*3
    assert routes.groupby(["variant","endpoint_id","inlet"])[["start","outlet"]].nunique().eq(1).all().all()
    assert len(d)==216*len(METRICS)*3
    valid=d[d.all_defined]
    np.testing.assert_allclose(valid.B_G+valid.B_N+valid.I_GN,valid.B_total,atol=1e-9)
    assert d.loc[~d.all_defined,"I_GN"].isna().all()
    assert r.loc[~r.reference_feasible,"regret"].isna().all()
    assert loc[PAIR].duplicated().sum()==0 and len(loc)==108
    assert (loc.alternative_cost_on_biased<=loc.baseline_cost_on_biased+1e-8).all()
    np.testing.assert_allclose(loc.alternative_cost_on_truth/loc.baseline_cost_on_truth-1,loc.regret,atol=1e-10)
    assert (loc.loc[(loc.positive_regret)&(loc.exposure=="outside_band"),"affected_biased_traversals"]>0).all()
    count,err=audit_paths(r,routes,terminals,cfg,prior)
    return dict(status="passed",paired_designs=108,core_four_cell_configurations=432,
                networks=len(r),inlet_path_rows=len(routes),archived_unique_networks=count,
                exact_replay_tables=nfiles,identical_archive=True,fixed_terminal_records=len(terminals),
                decomposition_rows=len(d),complete_decompositions=len(valid),
                max_reference_path_cost_reaudit_abs_error=float(err),
                config_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in (CONFIG,DESIGN,DESIGN.parent/cfg["propagation_design"])})


if __name__=="__main__":
    report=verify()
    (ROOT/"results/verification/geological_bias.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report),flush=True)
