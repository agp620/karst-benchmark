"""Reproduce the sealed-access, terminal-feedback and path-ranking comparisons."""
import argparse
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from costfields.planar_integration import evaluate, prices
from experiments import connectivity, uncertainty_propagation
from geology.synthetic_models import load_models
from geology.perturbations import change, interface_distance, weak_nodes
from routing.lattice import Lattice

ROOT = connectivity.ROOT
OUT = ROOT / "results" / "mechanisms"
COMBINATION = ["geometry_id", "perturbation_id", "endpoint_id"]


def sealed_graphs():
    cfg = json.loads(connectivity.DESIGN.read_text())
    geometry, models = load_models()
    old = pd.read_csv(connectivity.OUT / "records.csv").query("sealed")
    keys = ["case", "dx", "dz", "phase", "neighbors"]
    reach = old.pivot(index=keys, columns="routing_rule", values="connected")
    physical = old.query("routing_rule == 'Rref'").set_index(keys).continuous_connected
    rows = []
    for case, step, phase, neighbors in connectivity.design(cfg):
        key = (case["name"], step[0], step[2], phase, neighbors)
        ref = reach.loc[key]
        grid, _, _ = connectivity.grids(tuple(map(tuple, cfg["bounds_m"])), tuple(step), phase, neighbors)
        model, _ = connectivity.geology(case, cfg, models, geometry["models"])
        counts = dict(point_queries=0, edge_queries=0)
        weak, gate = evaluate(model, grid.a, grid.b, cfg["subintervals"], counts=counts)
        ends = connectivity.terminals(grid, bool(model.faults))
        rules = [("R4", 0), ("R5a", 0)] + [("R5b", r) for r in (1, 2, 5, 10)]
        for rule, radius in rules:
            permit = connectivity.support(model, grid, weak, gate, radius, cfg["subintervals"], counts)
            weights = prices(grid.length, weak, permit, 1., np.inf, rule != "R4")
            connected = grid.route(weights, *ends)[0] is not None
            if rule == "R4" or radius == 5:
                assert connected == ref["R4" if rule == "R4" else "R5"]
            rows.append(dict(zip(keys, key)) | dict(rule=rule, radius_m=radius,
                        physical_open=physical.loc[key], reference_connected=ref.Rref,
                        connected=connected, false_connected=connected and not ref.Rref,
                        missed_connected=ref.Rref and not connected))
    return pd.DataFrame(rows)


def profile(xyz, ends):
    """Node heights on each clamped inlet-to-outlet elevation profile."""
    axis = ends[-1] - ends[:-1]
    offset = xyz[:, None, :2] - ends[None, :-1, :2]
    t = (offset * axis[:, :2]).sum(axis=2) / (axis[:, :2]**2).sum(axis=1)
    return ends[:-1, 2] + t.clip(0, 1) * axis[:, 2]


def terminal_conditions():
    cfg = json.loads(uncertainty_propagation.DESIGN.read_text())
    grid = Lattice(cfg["bounds_m"], cfg["core_step_m"])
    _, models = load_models()
    terminals = pd.read_csv(uncertainty_propagation.OUT / "terminals.csv").query("panel == 'core'")
    rows = []
    for (gid, perturbation), group in terminals.groupby(COMBINATION[:2]):
        model = models[gid]
        kind, level = perturbation.split("_")
        perturbed = change(model, kind, cfg["levels"][kind][("low", "high").index(level)], cfg)
        old = weak_nodes(model, grid.xyz)
        new = weak_nodes(perturbed, grid.xyz)
        bed, changed_bed = model.beds[0], perturbed.beds[0]
        window_change = np.nan
        if bed.windows:
            w, v = bed.windows[0], changed_bed.windows[0]
            window_change = max(np.hypot(w.x_m-v.x_m, w.y_m-v.y_m),
                                abs(w.radius_m-v.radius_m)) / w.radius_m
        for endpoint, design in group.groupby("endpoint_id"):
            sites = design.sort_values("site")
            base, updated = sites.baseline_node.to_numpy(), sites.mapped_node.to_numpy()
            targets = np.asarray(cfg["groups"][endpoint]["sites"])
            np.testing.assert_array_equal(base, uncertainty_propagation.mapped_from_labels(grid, old, targets, cfg))
            np.testing.assert_array_equal(updated, uncertainty_propagation.mapped_from_labels(grid, new, targets, cfg))
            source, target = grid.xyz[base], grid.xyz[updated]
            displacement = np.linalg.norm(target-source, axis=1).max()
            span = np.linalg.norm(source[:-1]-source[-1], axis=1).max()
            mid_shift = ((perturbed.stratigraphic_coordinate(source)-changed_bed.offset_m)
                         - (model.stratigraphic_coordinate(source)-bed.offset_m))
            margin_shift = np.abs(mid_shift).max() + abs(changed_bed.thickness_m-bed.thickness_m)/2
            rows.append(dict(geometry_id=gid, perturbation_id=perturbation, endpoint_id=endpoint,
                        level=level, moved=bool(displacement), baseline_gap_over_h=
                        interface_distance(model, source).min()/bed.thickness_m,
                        contact_shift_over_h=margin_shift/bed.thickness_m, window_change_over_radius=window_change,
                        changed_node_fraction=(old != new).mean(), old_site_blocked=bool(new[base].any()),
                        displacement_m=displacement, displacement_over_chord=displacement/span,
                        mean_profile_shift_m=np.abs(profile(grid.xyz, target)-profile(grid.xyz, source)).mean()))
    designs = pd.DataFrame(rows)
    q = pd.read_csv(uncertainty_propagation.OUT / "quartets.csv").query(
        "panel == 'core' and routing_rule == 'R4' and metric == 'occupied_distance'")
    effects = q.pivot(index=COMBINATION+["field_seed"], columns="feedback", values="D_FE").reset_index()
    result = designs.merge(effects, on=COMBINATION, validate="one_to_many")
    assert len(result) == len(q)//2 and (result.groupby(COMBINATION).size() == len(cfg["seeds"])).all()
    tol = cfg["dominance_tolerance"]
    for mode in ("fixed", "updated"):
        result[mode+"_mapping"] = result[mode] < -tol
    return designs, result


def feedback_stability(effects):
    """Enumerate the six-layout bootstrap, keeping each layout intact across geologies."""
    grouped = effects[effects.moved].groupby("endpoint_id")
    blocks = grouped.agg(moved=("moved", "size"), fixed=("fixed_mapping", "sum"),
                         updated=("updated_mapping", "sum"))
    blocks = blocks.reindex(sorted(effects.endpoint_id.unique()), fill_value=0)
    selections = np.array(list(product(range(len(blocks)), repeat=len(blocks))))
    sums = blocks.to_numpy()[selections].sum(axis=1)
    valid = sums[:, 0] > 0
    delta = (sums[valid, 2]-sums[valid, 1])/sums[valid, 0]
    low, high = np.quantile(delta, [.025, .975])
    return pd.DataFrame([dict(layouts=len(blocks), draws=len(selections), valid_draws=valid.sum(),
                         delta=(blocks.updated.sum()-blocks.fixed.sum())/blocks.moved.sum(),
                         lower=low, upper=high)])


def path_rankings():
    directory = ROOT / "results" / "geological_bias"
    data = pd.read_csv(directory / "records.csv").query(
        "regime == 'finite' and geology == 'biased' and routing_rule in ('R4','R0d')")
    keys = ["variant", "endpoint_id", "field_seed"]
    ranked = data.pivot(index=keys, columns="routing_rule", values=[
        "model_reference_cost", "reference_cost", "model_reference_optimum", "reference_optimum",
        "path_id", "p90_m", "truth_weak_m"])
    tol = json.loads((ROOT / "configs" / "geological_bias.json").read_text())["comparison_atol"]
    result = pd.DataFrame(index=ranked.index)
    for name, col, opt in [("biased","model_reference_cost","model_reference_optimum"),
                           ("reference","reference_cost","reference_optimum")]:
        difference = (ranked[col].R4-ranked[col].R0d).astype(float)
        optimum = ranked[opt].R4.astype(float)
        np.testing.assert_allclose(optimum, ranked[opt].R0d.astype(float))
        scaled = difference / optimum
        result[name+"_difference"] = difference
        result[name+"_relative_difference"] = scaled
        result[name+"_order"] = np.select([scaled < -tol, scaled > tol], ["lower","higher"], default="tie")
    result["same_paths"] = ranked.path_id.R4 == ranked.path_id.R0d
    result["geology_rescoring_difference"] = result.reference_difference - result.biased_difference
    result["reference_weak_union_change_m"] = ranked.truth_weak_m.R4 - ranked.truth_weak_m.R0d
    result["p90_change_m"] = ranked.p90_m.R4 - ranked.p90_m.R0d
    exposure = pd.read_csv(directory / "exposure.csv")[keys+["exposure","minimum_relative_detour"]]
    return result.reset_index().merge(exposure, on=keys, validate="one_to_one")


def run(out):
    graphs = sealed_graphs()
    designs, effects = terminal_conditions()
    tables = dict(sealed_graphs=graphs, terminal_conditions=designs, paired_feedback=effects,
                  feedback_stability=feedback_stability(effects), path_rankings=path_rankings())
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        for name, frame in tables.items():
            frame.to_csv(Path(tmp)/(name+".csv"), index=False)
        for name in tables:
            (Path(tmp)/(name+".csv")).replace(out/(name+".csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
