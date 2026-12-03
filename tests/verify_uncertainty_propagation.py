"""Replay both grids and check matching, terminal constraints and path prices."""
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

from analysis.uncertainty_propagation import KEY, METRICS
from costfields.cost_model import CostField
from experiments.uncertainty_propagation import DESIGN, OUT, ROOT, signature
from geology.synthetic_models import CONFIG, load_models
from geology.perturbations import change, weak_nodes, weak_lengths
from routing.lattice import Lattice


def replay():
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory() as directory:
        fresh = Path(directory)
        for module in ("experiments.uncertainty_propagation", "analysis.uncertainty_propagation"):
            subprocess.run([sys.executable, "-B", "-m", module, "--out", directory],
                           cwd=ROOT, env=env, check=True)
        for name in ("records", "feedback", "terminals", "floor_bounds", "quartets", "conditions", "rule_transitions",
                     "variance", "variance_nested", "cross_grid_distances", "cross_grid_dominance"):
            frames = [pd.read_csv(p / (name + ".csv")).drop(columns=["runtime", "peak_memory"], errors="ignore")
                      for p in (OUT, fresh)]
            pd.testing.assert_frame_equal(*frames, check_exact=True)
        with gzip.open(OUT / "paths.json.gz", "rb") as original, gzip.open(fresh / "paths.json.gz", "rb") as copy:
            assert original.read() == copy.read()


def smooth_reference(field, a, b, ends):
    """Gaussian quadrature on intervals separated by kinks of the L2 field."""
    nodes, weights = np.polynomial.legendre.leggauss(12)
    axis = ends[1]-ends[0]
    samples, masses = [], []
    for left,right in zip(a,b):
        line = np.array([left,right])
        proj=(line[:,:2]-ends[0,:2])@axis[:2]/np.dot(axis[:2],axis[:2])
        cuts=[0.,1.]
        def add_root(target,v0,v1,t0,t1):
            if min(v0,v1)<target<max(v0,v1):
                cuts.append(t0+(t1-t0)*(target-v0)/(v1-v0))
        for limit in (0.,1.):
            add_root(limit,*proj,0.,1.)
        for fault in field.model.faults:
            add_root(0.,*fault.signed_distance(line,field.model.anchor[2]),0.,1.)
        spans = np.unique(cuts)
        heights = np.interp(spans,[0,1],line[:,2])-ends[0,2]-axis[2]*np.clip(np.interp(spans,[0,1],proj),0,1)
        for j in range(len(spans)-1):
            add_root(0.,heights[j],heights[j+1],spans[j],spans[j+1])
        cuts=np.unique(cuts)
        for low,high in zip(cuts[:-1],cuts[1:]):
            t=low+(high-low)*(1+nodes)/2
            samples.extend(left+t[:,None]*(right-left))
            masses.extend(np.linalg.norm(right-left)*(high-low)*weights/2)
    return np.dot(masses,field(np.array(samples),"L2",ends))


def check_routes(records, terminals, paths, design):
    geology, models = load_models()
    grids = {panel: Lattice(design["bounds_m"], design[key])
             for panel, key in (("core", "core_step_m"), ("transfer", "transfer_step_m"))}
    for (panel, geometry, kind_level), t in terminals.groupby(["panel", "geometry_id", "perturbation_id"]):
        grid, base = grids[panel], models[geometry]
        kind, level = kind_level.split("_")
        perturbed = change(base, kind, design["levels"][kind][int(level == "high")], design)
        target = np.array(t.site_xyz.map(json.loads).tolist())
        for model, nodecol, coordcol in [(base, "baseline_node", "baseline_xyz"),
                                         (perturbed, "mapped_node", "mapped_xyz")]:
            coords = grid.xyz[t[nodecol].to_numpy()]
            np.testing.assert_array_equal(coords, np.array(t[coordcol].map(json.loads).tolist()))
            assert not weak_nodes(model, coords).any()
            assert np.all(np.linalg.norm((coords-target)[:, :2], axis=1) <= design["horiz_search_radius_m"])
            assert np.all(abs((coords-target)[:, 2]) <= design["depth_halfwindow_m"])
    endpoints = ["panel", "geometry_id", "perturbation_id", "endpoint_id"]
    lookup = dict(tuple(terminals.groupby(endpoints)))
    for panel, routes in paths.items():
        for key, pair in routes.items():
            assert signature([np.array(line) for line in pair]) == key
    for group_key, group in records.groupby(endpoints):
        t = lookup[group_key].sort_values("site")
        for row in group.drop_duplicates(["path_id", "configuration"]).itertuples():
            ends = t.mapped_node if row.configuration[-1] == "1" else t.baseline_node
            for i, line in enumerate(paths[row.panel][row.path_id]):
                assert (line[0], line[-1]) == (ends.iloc[i], ends.iloc[-1])
    # Reprice the stored edge sequences without the experiment's pricing routine.
    # Each model uses a distinct high-amplitude perturbation, including local uplift and fault.
    selections = {"S1":"P4", "S2":"P3", "S3":"P5", "S4":"P8"}
    grid = grids["core"]
    count = 0
    for name, kind in selections.items():
        subset = records.query("panel=='core' and geometry_id==@name and kind==@kind and level=='high'"
                               " and endpoint_id=='E4' and field_seed==20261202")
        base = models[name]
        current = change(base, kind, design["levels"][kind][1], design)
        for field, model in enumerate([base, current]):
            truth = weak_lengths(model, grid)[1]
            t = lookup[("core", name, kind+"_high", "E4")].sort_values("site")
            for row in subset[subset.configuration.str[1] == str(field)].itertuples():
                pcs = paths["core"][row.path_id]
                prefs = t.mapped_node if row.feedback == "updated" and row.configuration[-1]=="1" else t.baseline_node
                lengths, total_cost = [], 0.
                for i, line in enumerate(pcs):
                    ids = grid.edge_ids(np.asarray(line))
                    lengths.extend(ids.tolist())
                    a,b = grid.a[ids],grid.b[ids]
                    ends = grid.xyz[[prefs.iloc[i],prefs.iloc[-1]]]
                    params = geology["cost"] | {"seed":row.field_seed}
                    host = CostField(model,params | {"weak":params["carbonate"]})
                    contrast = params["weak"]-params["carbonate"]
                    if row.routing_rule=="R4":
                        total_cost += smooth_reference(host,a,b,ends)+contrast*truth[ids].sum()
                    else:
                        prices = [host(p,"L2",ends)+contrast*weak_nodes(model,p) for p in (a,b)]
                        total_cost += np.dot(grid.length[ids],(prices[0]+prices[1])/2)
                edges, multiplicity = np.unique(lengths, return_counts=True)
                length = grid.length[edges].sum()
                np.testing.assert_allclose([total_cost, length, truth[edges].sum(),
                                            grid.length[edges[multiplicity>1]].sum()/length],
                                           [row.path_cost, row.network_length, row.weak_length, row.shared_fraction],
                                           atol=1e-8, rtol=1e-12)
                count += 1
    assert count == 64
    return count


def verify():
    replay()
    design = json.loads(DESIGN.read_text())
    records = pd.read_csv(OUT/"records.csv")
    terminals = pd.read_csv(OUT/"terminals.csv")
    q = pd.read_csv(OUT/"quartets.csv")
    f = pd.read_csv(OUT/"feedback.csv")
    cross = pd.read_csv(OUT/"cross_grid_distances.csv")
    with gzip.open(OUT/"paths.json.gz", "rt") as stream:
        paths = json.load(stream)
    assert not records.duplicated(KEY+["configuration"]).any()
    assert records.groupby(KEY).configuration.nunique().eq(4).all()
    for panel, size in [("core",576), ("transfer",64)]:
        g = records[records.panel==panel]
        assert len(g)==size*2*2*4 and g.connected.all()
        assert len(g[KEY].drop_duplicates().groupby(["routing_rule","feedback"]).size())==4
        assert g[KEY].drop_duplicates().groupby(["routing_rule","feedback"]).size().eq(size).all()
    keys = [k for k in KEY if k!="feedback"]+["configuration"]
    unchanged = records[(~records.moved)|records.configuration.isin(["C00","C10"])]
    assert unchanged.groupby(keys)[["path_id","path_cost"]].nunique().eq(1).all().all()
    assert f[~f.moved].path_changed.eq(False).all()
    unmoved = q[~q.moved]
    np.testing.assert_allclose(unmoved.mapping,0,atol=1e-10)
    np.testing.assert_allclose(unmoved.interaction,0,atol=1e-10)
    np.testing.assert_allclose(q.symmetric_field+q.symmetric_mapping,q.joint,atol=1e-10)
    assert len(q)==len(records)//4*len(METRICS)
    assert len(cross)==1024 and cross.buffer_crossgrid.between(0,1).all() and (cross.p90_crossgrid_m>=0).all()
    checks = check_routes(records,terminals,paths,design)
    return dict(core_quartets_per_rule_and_profile=576,transfer_quartets_per_rule_and_profile=64,
                configuration_rows=len(records),matched_feedback_comparisons=len(f),
                scientific_csv_files_replayed=11,all_path_sequences_replayed=True,
                unique_path_pairs={p:len(t) for p,t in paths.items()},repriced_configurations=checks,
                endpoint_mapping_rows_checked=len(terminals),symmetric_identity_rows=len(q),
                crossgrid_network_comparisons=len(cross),design_sha256=hashlib.sha256(DESIGN.read_bytes()).hexdigest(),
                geology_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest())


if __name__=="__main__":
    report = verify()
    (ROOT/"results/verification/uncertainty_propagation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report),flush=True)
