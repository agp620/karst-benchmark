"""Replay the planar reference controls and compare them with the archived results."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from experiments.reference_validation import DESIGN, OUT, ROOT
from geology.synthetic_models import CONFIG


# Absolute tolerances use the column's own units. Only the cost columns also
# scale with the reference value. Search workload is checked separately below.
LENGTH = (1e-9, 0.0)
COST = (1e-9, 1e-12)
PORTABLE_TOLERANCES = {
    "probes": {"reference_weak_m": LENGTH, "integrated_weak_m": LENGTH, "error_m": LENGTH},
    "edges": {"max_weak_error_m": LENGTH, "max_edge_cost_error": COST},
    "graphs": {"path_cost": COST, "network_length": LENGTH, "weak_length": LENGTH,
               "reference_cost": COST, "relative_error": (1e-12, 0.0)},
    "continuous": {"graph_cost": COST, "continuous_cost": COST, "excess_pct": (1e-9, 0.0)},
}


def compare_table(name, baseline, replay, portable):
    pd.testing.assert_index_equal(baseline.columns, replay.columns, exact=True)
    tolerances = PORTABLE_TOLERANCES[name] if portable else {}
    excluded = list(tolerances)
    if portable and name == "graphs":
        # Provisional shortest paths may visit different edges before convergence.
        for records in (baseline, replay):
            counts = records["evaluated"]
            assert pd.api.types.is_integer_dtype(counts) and counts.between(1, records["edges"]).all(), \
                "Invalid evaluated-edge count"
        excluded.append("evaluated")
    pd.testing.assert_frame_equal(baseline.drop(columns=excluded),
                                  replay.drop(columns=excluded), check_exact=True)
    for column, (atol, rtol) in tolerances.items():
        np.testing.assert_allclose(replay[column], baseline[column], atol=atol, rtol=rtol,
                                   equal_nan=True, err_msg=f"{name}.{column}")


def compare_paths(baseline, replay, portable):
    if not portable:
        assert baseline.read_bytes() == replay.read_bytes(), "Archived and replayed path files differ"
        return
    originals = json.loads(baseline.read_text(encoding="utf8"))
    reruns = json.loads(replay.read_text(encoding="utf8"))
    for original, rerun in zip(originals, reruns, strict=True):
        key = (original["case"], original["grid"], original["rule"])
        assert original.keys() == rerun.keys(), key
        for field in original:
            if field == "continuous":
                points, expected = np.asarray(rerun[field]), np.asarray(original[field])
                assert points.shape == expected.shape, key
                np.testing.assert_allclose(points, expected, atol=LENGTH[0], rtol=0, err_msg=str(key))
            else:
                assert rerun[field] == original[field], (key, field)


def verify(portable=False):
    frames = {}
    with TemporaryDirectory() as temp:
        subprocess.run([sys.executable,"-B","-m","experiments.reference_validation","--out",temp],cwd=ROOT,check=True)
        for name in PORTABLE_TOLERANCES:
            baseline, replay = [pd.read_csv(folder / (name + ".csv")).drop(
                columns=["runtime", "peak_memory"], errors="ignore") for folder in (OUT, Path(temp))]
            compare_table(name, baseline, replay, portable)
            if portable and name == "graphs":
                work_delta = replay["evaluated"] - baseline["evaluated"]
            frames[name] = replay
        compare_paths(OUT / "paths.json", Path(temp) / "paths.json", portable)
    graphs, probes = frames["graphs"], frames["probes"]
    edges, continuous = frames["edges"], frames["continuous"]
    assert len(graphs)==64 and graphs.connected.eq(graphs.reference_connected).all()
    seal=graphs[graphs.routing_rule.str.endswith("_seal") & graphs.connected]
    assert len(seal) and seal.weak_length.eq(0).all()
    results=graphs.set_index(["perturbation_id","grid_id","routing_rule"])
    def linked(case,grid,rule):
        return results.at[(case,grid,rule),"connected"]
    assert not linked("S3_narrow","100x100x50","R5_seal") and linked("S3_narrow","50x50x25","R5_seal")
    assert linked("S4_touch","50x50x25","R4_seal") and not linked("S4_touch","50x50x25","R5_seal")
    assert graphs.pruned.gt(0).any()
    assert continuous.excess_pct.min()>=-1e-9
    report=dict(status="passed", mode="portable" if portable else "strict",
                replay=("selected and reference graph paths identical; numerical fields within tolerance; search workload reported separately"
                        if portable else "all scientific fields and path sequences identical"),
                directed_probes=len(probes),edge_occurrences=int(edges.edges.sum()),graph_searches=len(graphs),
                connected=int(graphs.connected.sum()),disconnected=int((~graphs.connected).sum()),
                connectivity_mismatches=int(graphs.connected.ne(graphs.reference_connected).sum()),
                max_weak_length_error_m=max(edges.max_weak_error_m.max(),probes.error_m.max()),
                max_grid_edge_cost_error=edges.max_edge_cost_error.max(),max_relative_optimum_error=graphs.relative_error.max(),
                sealed_connected=len(seal),sealed_max_weak_length_m=seal.weak_length.max(),
                searches_pruning_edges=int(graphs.pruned.gt(0).sum()),continuous_comparisons=len(continuous),
                config_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (CONFIG,DESIGN)})
    if portable:
        report["evaluated_edge_counts"] = {
            "searches_with_different_counts": int(work_delta.ne(0).sum()),
            "max_absolute_difference": int(work_delta.abs().max()),
            "total_difference_replay_minus_archive": int(work_delta.sum()),
        }
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="Require exact archived values (default)")
    mode.add_argument("--portable", action="store_true", help="Allow roundoff in specified numerical fields")
    parser.add_argument("--report", type=Path, help="Write the verification report to this path")
    args = parser.parse_args()
    output = json.dumps(verify(portable=args.portable), indent=2)
    target = args.report
    if target is None and not args.portable:
        target = ROOT / "results/verification/reference_validation.json"
    if target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(output + "\n", encoding="utf8")
    print(output)
