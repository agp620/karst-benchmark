"""Replay GemPy, verify the observation split and independently score all saved routes."""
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
from analysis.geological_reconstruction import PAIR
from costfields.cost_model import CostField
from experiments.geological_reconstruction import DESIGN,OUT,ROOT,designs
from geology.synthetic_models import CONFIG,load_models
from geology.perturbations import HORIZON_ATOL,weak_nodes
from geology.reconstruction import HorizonGrid
from metrics.record import COLUMNS,ID
from reference.planar_paths import exact_edges
from routing.lattice import Lattice


def replay():
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    names=["observations","geology","records","terminals","quartets","error_decomposition","model_response","geology_regret_correlations"]
    with TemporaryDirectory() as temp:
        fresh=Path(temp)
        for module in ("experiments.geological_reconstruction","experiments.reconstructed_networks","analysis.geological_reconstruction"):
            subprocess.run([sys.executable,"-B","-m",module,"--out",temp],cwd=ROOT,env=env,check=True)
        for name in names:
            frames=[pd.read_csv(p/(name+".csv")).drop(columns=["runtime","peak_memory"],errors="ignore") for p in (OUT,fresh)]
            pd.testing.assert_frame_equal(*frames,check_exact=False,atol=1e-9,rtol=1e-12)
        with np.load(OUT/"horizons.npz") as u,np.load(fresh/"horizons.npz") as v:
            assert set(u.files)==set(v.files) and len(u.files)==24
            for key in u.files:
                np.testing.assert_allclose(u[key],v[key],atol=1e-8,rtol=0)
        with gzip.open(OUT/"paths.json.gz","rb") as u,gzip.open(fresh/"paths.json.gz","rb") as v:
            assert u.read()==v.read()
    return len(names)


def inspect(out):
    cfg,prior=designs()
    geo,models=load_models()
    r=pd.read_csv(out/"records.csv")
    obs=pd.read_csv(out/"observations.csv")
    g=pd.read_csv(out/"geology.csv")
    t=pd.read_csv(out/"terminals.csv").set_index(["fit_id","concept_id","endpoint_id","site"]).sort_index()
    q=pd.read_csv(out/"quartets.csv")
    n=pd.read_csv(out/"error_decomposition.csv")
    assert len(g)==48 and g.fit_id.nunique()==24 and len(r)==6912
    assert r.groupby(PAIR+["routing_rule"]).configuration.nunique().eq(4).all()
    assert not r.duplicated(ID).any() and set(COLUMNS)<=set(r.columns) and r.connected.all()
    assert (r.runtime>0).all() and (r.peak_memory>0).all() and (r.regret>=-cfg["comparison_atol"]).all()
    np.testing.assert_allclose(q.symmetric_field+q.symmetric_mapping,q.joint,atol=1e-9)
    np.testing.assert_allclose(n.B_G+n.B_N+n.I_GN,n.B_total,atol=1e-8)
    assert n.query("metric=='regret' and routing_rule=='R4'").I_GN.abs().max()<1e-9
    grid=Lattice(prior["bounds_m"],prior["core_step_m"])
    axes=[np.arange(lo+step/2,hi,step) for (lo,hi),step in zip(prior["bounds_m"],cfg["validation_cell_m"])]
    xy={(x,y) for x in axes[0] for y in axes[1]}
    assert xy.isdisjoint(set(zip(obs.x,obs.y)))
    xyz=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
    with np.load(out/"horizons.npz") as archive:
        for model in g.itertuples():
            o=obs[(obs.geometry_id==model.geometry_id)&(obs.layout==model.layout)&
                  (obs.observation_seed==model.observation_seed)&(obs["rank"]<=model.holes)]
            assert o[o.source=="hole"].site.nunique()==model.holes
            assert set(o.source)=={"hole","outcrop","section"}
            assert (o.kind=="contact").sum()==model.picks
            for _,site in o[o.kind=="interval"].groupby("site"):
                site=site.sort_values("z")
                assert site.z.iloc[0]==cfg["log_z_m"][0] and site.end_z.iloc[-1]==cfg["log_z_m"][1]
                np.testing.assert_allclose(site.end_z.to_numpy()[:-1],site.z.to_numpy()[1:])
            b,h=archive[model.fit_id]
            disk=(model.window_x,model.window_y,model.window_radius) if model.window_radius>0 else None
            fit=HorizonGrid(grid.axes[:2],b,h,disk,model.geometry_id=="S2" and model.concept=="omitted")
            states=[weak_nodes(models[model.geometry_id],grid.xyz),fit.weak(grid.xyz)]
            mapped=t.loc[(model.fit_id,model.concept)]
            for (group,site),term in mapped.iterrows():
                target=np.array(prior["groups"][group]["sites"][site])
                diff=grid.xyz-target
                allowed=(np.hypot(diff[:,0],diff[:,1])<=prior["horiz_search_radius_m"]) & (abs(diff[:,2])<=prior["depth_halfwindow_m"])
                for weak,node in zip(states,[term.base_node,term.mapped_node]):
                    # Resolve ties in physical coordinates, independently of the production sort.
                    best=min(np.flatnonzero(allowed & ~weak),key=lambda j:(diff[j]@diff[j],abs(diff[j,2]),j))
                    assert best==node
            pred=fit.weak(xyz)
            expected=models[model.geometry_id].weak(xyz)
            np.testing.assert_array_equal([sum(mask.ravel()) for mask in
                       [expected&pred,~expected&~pred,~expected&pred,expected&~pred]],
                       [model.tp,model.tn,model.fp,model.fn])
    assert g.groupby("fit_id").observations_sha256.nunique().eq(1).all()
    with gzip.open(out/"paths.json.gz","rt") as f:
        paths=json.load(f)
    costs={}
    params=geo["cost"]
    nodes,w=np.polynomial.legendre.leggauss(12)
    for seed in cfg["field_seeds"]:
        homogeneous=CostField(models["S0"],params|{"seed":seed})
        mean=sum(wt/2*homogeneous(grid.a+(grid.b-grid.a)*(1+x)/2,"L1") for x,wt in zip(nodes,w))
        for name in cfg["models"]:
            weak=exact_edges(geo["models"][name],models[name].anchor,grid.a,grid.b,horizon_atol=HORIZON_ATOL)[0]
            costs[name,seed]=grid.length*mean+(params["weak"]-params["carbonate"])*weak
    cache={}
    max_error=0.
    for fingerprint,lines in paths.items():
        assert hashlib.sha256(json.dumps(lines,separators=(",",":")).encode()).hexdigest()==fingerprint
        cache[fingerprint]=[grid.edge_ids(np.array(line)) for line in lines]
    for row in r.itertuples():
        edges=cache[row.path_id]
        check=sum(costs[row.geometry_id,row.field_seed][ids].sum() for ids in edges)
        max_error=max(max_error,abs(check-row.reference_cost))
        endpoints=t.loc[(row.fit_id,row.concept_id,row.endpoint_id)]
        ends=endpoints["mapped_node" if row.configuration[-1]=="1" else "base_node"]
        for j,line in enumerate(paths[row.path_id]):
            assert (line[0],line[-1])==(ends.at[j],ends.at[2])
        np.testing.assert_allclose([check,check/row.reference_optimum-1,grid.length[np.unique(np.concatenate(edges))].sum()],
                                   [row.reference_cost,row.regret,row.network_length],atol=1e-8,rtol=1e-12)
    assert len(r[PAIR].drop_duplicates())==576
    return dict(status="passed",gempy_fits=g.fit_id.nunique(),interpretations=len(g),networks=len(r),
                paired_network_designs=576,unique_paths=len(paths),heldout_columns=len(xy),heldout_voxels=int(np.prod(xyz.shape[:3])),
                propagation_effect_rows=len(q),bias_effect_rows=len(n),path_cost_reaudit_max_abs_error=max_error,
                max_weak_edge_discrepancy_m=float(r.max_edge_audit_m.max()),
                config_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [CONFIG,DESIGN,CONFIG.parent/"uncertainty_propagation.json"]})


if __name__=="__main__":
    tables=replay()
    report=inspect(OUT)|{"replayed_tables":tables,"identical_path_archive":True}
    (ROOT/"results/verification/geological_reconstruction.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report),flush=True)
