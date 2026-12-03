"""Verify the numerical benchmark against frozen records and replay it from a clean checkout."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def mechanism_claims(root):
    folder = root/"results/mechanisms"
    graphs = pd.read_csv(folder/"sealed_graphs.csv")
    rates = graphs.groupby(["rule","radius_m"]).agg(
        n=("connected","size"), false=("false_connected","sum"), missed=("missed_connected","sum"))
    assert len(rates) == 6 and (rates.n == 292).all()
    assert rates.false.tolist() == [28,0,0,0,0,0] and rates.missed.tolist() == [0,0,0,0,5,15]
    origins = graphs.query("radius_m==5 and missed_connected").groupby("case").size().to_dict()
    assert origins == {"J25_4":2, "W4":3}
    designs = pd.read_csv(folder/"terminal_conditions.csv")
    assert len(designs)==192 and designs.moved.sum()==56 and designs.old_site_blocked.sum()==39
    bands = pd.cut(designs.baseline_gap_over_h, [-1,.5,1,np.inf])
    assert designs.groupby(bands,observed=True).moved.sum().tolist() == [46,8,2]
    moved = pd.read_csv(folder/"paired_feedback.csv").query("moved")
    rates = moved.groupby(moved.mean_profile_shift_m>12.5)[["fixed_mapping","updated_mapping"]].sum()
    assert rates.to_numpy().tolist() == [[22,27],[41,72]]
    stability = pd.read_csv(folder/"feedback_stability.csv").iloc[0]
    assert stability.valid_draws == 6**6
    np.testing.assert_allclose([stability.lower,stability.delta,stability.upper],[.123188,.214286,.317829],atol=1e-6)
    ranks = pd.read_csv(folder/"path_rankings.csv")
    assert len(ranks)==108 and ranks.same_paths.sum()==72
    assert ranks.exposure.value_counts().to_dict() == {
        "reference_path": 54, "competitive_only": 10, "outside_band": 44}
    changed = ranks.loc[~ranks.same_paths]
    assert changed.biased_order.eq("lower").all()
    assert changed.reference_order.value_counts().to_dict() == {"lower":27,"higher":9}
    reversal = changed.query("reference_order=='higher'")
    assert reversal.exposure.value_counts().to_dict()=={"reference_path":7,"competitive_only":1,"outside_band":1}
    return dict(gate_graphs=292, clearance_missed_at_1_2_5_10_m=[0,0,5,15],
                remapped_combinations=56, profile_gain_percentage_points=100*stability.delta,
                changed_path_pairs=36, reversed_path_pairs=len(reversal))


def response_diagnostics(root):
    folder = root / "results/diagnostics"
    contrasts = pd.read_csv(folder / "elevation_sensitivity.csv")
    keys = ["geometry_id", "perturbation_id", "endpoint_id", "field_seed"]
    paired = contrasts.pivot(index=["elevation_penalty_per_m", *keys], columns="feedback", values="dominance")
    assert not paired.isna().any().any()
    groups = paired.groupby(level="elevation_penalty_per_m")
    assert groups.size().to_dict() == {0.:168, .001:168, .002:168, .004:168}
    mapping = paired.eq("mapping").groupby(level="elevation_penalty_per_m").sum()
    assert mapping[["fixed", "updated"]].to_numpy().tolist() == [[80,80],[72,94],[63,99],[62,105]]
    times = pd.read_csv(folder / "timing_components.csv")
    stages = ["field_bound", "interface_integration", "graph", "screening", "other"]
    assert (times[stages] >= 0).all().all()
    np.testing.assert_allclose(times[stages].sum(axis=1), times.runtime, atol=1e-12, rtol=0)
    archive = pd.read_csv(root / "results/generator_comparison/routing_performance.csv")
    run_keys = ["geometry_id", "endpoint_id", "rule", "repeat"]
    original = archive[archive.rule.isin(["R4-full","R4-screen"])].set_index(run_keys).sort_index()
    timed = times.set_index(run_keys).sort_index()
    pd.testing.assert_index_equal(timed.index, original.index)
    np.testing.assert_array_equal(timed.edge_queries, original.edge_queries)
    np.testing.assert_allclose(timed.own_cost, original.own_cost, atol=1e-8, rtol=0)
    return dict(elevation_coefficients=len(mapping), remapped_comparisons_per_coefficient=168,
                component_timed_runs=len(timed))


def claims(root):
    def read(study, name):
        return pd.read_csv(root / "results" / study / (name+".csv"))
    graph = read("reference_validation", "graphs")
    assert len(graph)==64 and graph.connected.sum()==49 and (graph.connected==graph.reference_connected).all()
    rates = read("connectivity","summary").query("scope=='all'").set_index("rule")
    assert list(rates.loc[["R0d","R3","R4","R5"],"false_connected"])==[92,34,28,0]
    assert (rates.negatives==239).all() and (rates.positives==53).all() and rates.loc["R5","missed_connected"]==5
    q=read("uncertainty_propagation","quartets").query("panel=='core' and routing_rule=='R4' and metric=='occupied_distance'")
    moved=q[q.moved].groupby("feedback").dominance.value_counts()
    assert moved["fixed","mapping"]==63 and moved["updated","mapping"]==99
    q=q.query("feedback=='updated'")
    assert len(q)==576 and q.moved.sum()==168
    joint = read("uncertainty_propagation", "quartets").query("panel=='core' and routing_rule=='R4' and feedback=='updated'")
    medians = joint.groupby("metric").joint.median()
    assert medians[["occupied_distance", "buffer_distance"]].round(4).tolist() == [0.2844, 0.1655]
    assert round(medians.p90_m, 2) == 23.00
    assert medians[["path_cost", "normalized_length", "shared_fraction"]].eq(0).all()
    crossgrid = read("uncertainty_propagation", "cross_grid_dominance").query("routing_rule=='R4' and feedback=='updated'").copy()
    crossgrid["agree"] = crossgrid.core.eq(crossgrid.transfer)
    crossgrid_counts = crossgrid.groupby("metric").agree.agg(["sum", "size"])
    assert crossgrid_counts.to_dict("index") == {
        "buffer_distance": {"sum": 58, "size": 64}, "p90_m": {"sum": 48, "size": 64}}
    bias=read("geological_bias","corrections").query("routing_rule=='R4' and regime=='finite' and geology=='biased'")
    matched=bias.pivot(index=["variant","endpoint_id","field_seed"],columns="metric",values="direction")
    assert len(matched)==108 and (matched.regret=="higher").sum()==9
    assert ((matched.regret=="higher")&(matched.p90_m=="higher")).sum()==4
    rec=read("geological_reconstruction","model_response")
    fixed=rec.query("configuration=='C10'")
    assert fixed.fit_id.nunique()==24 and len(fixed)==48
    s3=fixed.query("geometry_id=='S3' and holes==16")
    means=100*s3.query("concept_id=='structured'").groupby("layout").regret_mean.mean()
    np.testing.assert_allclose(means.loc[["balanced","west"]],[.78,3.27],atol=.005)
    s3_structured = read("geological_reconstruction", "geology").query("geometry_id=='S3' and concept=='structured'")
    assert len(s3_structured) == 12 and s3_structured.truth_host_components.eq(1).all()
    assert s3_structured.host_components.eq(s3_structured.truth_host_components).all()
    window = read("geological_reconstruction", "geology").query("geometry_id=='S3' and holes==16 and concept=='omitted'")
    cell = json.loads((root / "configs/geological_reconstruction.json").read_text())["validation_cell_m"]
    assert len(window) == 4 and cell[:2] == [25, 25]
    window_cells = window.validation_columns - window.true_bed_columns
    assert window_cells.eq(316).all() and window.window_area_m2.eq(0).all()
    np.testing.assert_array_equal(window.truth_window_area_m2, window_cells * cell[0] * cell[1])
    native_s5 = read("generator_comparison", "records").query("geometry_id=='S5' and routing_rule=='pyKasso'").drop_duplicates("task")
    assert len(native_s5) == 81 and native_s5.reference_optimum.gt(0).all()
    costs = native_s5[["raw_reference_cost", "reference_cost"]].div(native_s5.reference_optimum, axis=0)
    assert (100 * (costs - 1)).median().round(2).tolist() == [-2.29, 18.46]
    unmapped = read("generator_comparison", "quartets").query("geometry_id=='S5' and not moved and metric=='node_distance'")
    stable = unmapped.pivot(index=["field_seed", "endpoint_id", "perturbation_id"],
                            columns="routing_rule", values="field")[["R4", "pyKasso"]]
    assert len(stable) == 21 and stable.notna().all().all()
    responsive = stable.gt(1e-9)
    assert responsive.R4.equals(responsive.pyKasso) and responsive.R4.sum() == 18
    h=read("generator_comparison","quartets").query("geometry_id=='S5' and moved and metric=='node_distance'").pivot(
          index=["field_seed","endpoint_id","perturbation_id"],columns="routing_rule",values="dominance")
    assert len(h)==15 and (h.R4==h.pyKasso).sum()==9 and ((h.R4!=h.pyKasso)&(h.pyKasso!="tie")&(h.R4!="tie")).sum()==5
    expected = json.loads((root / "tests/expected_claims.json").read_text(encoding="utf8"))
    seed_counts = []
    for seed, frame in q[q.moved].groupby("field_seed", sort=True):
        counts = frame.dominance.value_counts()
        agreement = h.xs(seed, level="field_seed")
        assert len(frame) == 56 and len(agreement) == 5 and len(matched.xs(seed, level="field_seed")) == 36
        seed_counts.append(dict(field_seed=int(seed), field_larger=int(counts.get("field", 0)),
                                mapping_larger=int(counts.get("mapping", 0)), tie=int(counts.get("tie", 0)),
                                higher_regret=int(matched.xs(seed, level="field_seed").regret.eq("higher").sum()),
                                s5_agreement=int(agreement.R4.eq(agreement.pyKasso).sum())))
    assert seed_counts == expected["by_field_seed"], seed_counts
    eff=read("generator_comparison","routing_performance")
    pairs=eff.pivot(index=["geometry_id","endpoint_id","repeat"],columns="rule",values="own_cost")
    assert len(eff)==315 and len(pairs)==45
    np.testing.assert_allclose(pairs["R4-full"],pairs["R4-screen"],rtol=0,atol=1e-8)
    speed=eff.groupby(["geometry_id","endpoint_id","rule"]).runtime.median().unstack()
    mechanisms = mechanism_claims(root)
    mechanisms.update(response_diagnostics(root))
    return dict(**mechanisms, by_field_seed=seed_counts, s5_same_responsive_designs=int(responsive.R4.sum()),
                s3_validation_window_cells=int(window_cells.iloc[0]),
                crossgrid_agreements=crossgrid_counts["sum"].to_dict(), reference_graph_searches=len(graph),sealed_negative=239,sealed_positive=53,field_mapping_quartets=len(q),
                remapped_quartets=int(q.moved.sum()),fixed_terminal_bias_designs=len(matched),geological_fits=24,
                holdout_moved=len(h),holdout_agreement=9,screen_full_pairs=len(pairs),
                median_paired_speedup=float((speed["R4-full"]/speed["R4-screen"]).median()))


def copy_repository(source, work):
    source = source.resolve()
    body = (source/"SHA256SUMS").read_bytes()
    hashes = {}
    for line in body.decode("utf8").splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or ":" in name or "\\" in name or name in hashes:
            raise ValueError(f"Invalid manifest entry {name}")
        src = (source/name).resolve()
        src.relative_to(source)
        dst = work/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha256(dst.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Checksum mismatch for {name}")
        hashes[name] = digest
    (work/"SHA256SUMS").write_bytes(body)
    for document in [work / "README.md", work / "REPRODUCE.md", *sorted((work / "docs").glob("*.md"))]:
        for link in re.findall(r"\]\(([^)]+)\)", document.read_text(encoding="utf8")):
            if not link.startswith(("https://", "#")):
                target = (document.parent/link.split("#",1)[0]).resolve()
                target.relative_to(work.resolve())
                if not target.exists():
                    raise FileNotFoundError(f"Broken link in {document.relative_to(work)}: {link}")
    return hashes


def validate(source, native_python=None):
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with TemporaryDirectory() as temp:
        work=Path(temp)/"karst-benchmark"
        hashes = copy_repository(source, work)
        identity = dict(manifest_sha256=sha256((work / "SHA256SUMS").read_bytes()).hexdigest())
        checked=claims(work)
        def run(*args, interpreter=sys.executable):
            result=subprocess.run([interpreter,"-B",*args],cwd=work,env=env,capture_output=True)
            if result.returncode:
                raise RuntimeError((args,(result.stdout+result.stderr).decode(errors="replace")[-2200:]))
            return result
        run("-m", "analysis.mechanisms", "--out", "replay/mechanisms")
        originals = sorted((work/"results/mechanisms").glob("*.csv"))
        rebuilt = sorted((work/"replay/mechanisms").glob("*.csv"))
        assert [p.name for p in originals] == [p.name for p in rebuilt] and len(rebuilt) == 5
        for old,new in zip(originals, rebuilt):
            pd.testing.assert_frame_equal(pd.read_csv(old),pd.read_csv(new),rtol=1e-11,atol=1e-12)
        identity["rebuilt_mechanism_tables"] = len(rebuilt)
        run("-m", "analysis.elevation_sensitivity", "--out", "replay/diagnostics")
        name = "elevation_sensitivity.csv"
        pd.testing.assert_frame_equal(pd.read_csv(work/"replay/diagnostics"/name),
                                      pd.read_csv(work/"results/diagnostics"/name),
                                      atol=1e-12, rtol=0)
        identity["elevation_sensitivity_replayed"] = True
        run("-m","experiments.run","quartet","--config","configs/quartet.json","--out","replay/example")
        cols=["configuration","path_sha256","path_cost","network_length","weak_length"]
        pd.testing.assert_frame_equal(pd.read_csv(work/"replay/example/records.csv")[cols],
                                      pd.read_csv(work/"examples/quartet/records.csv")[cols],check_exact=True)
        cfg=json.loads((work/"configs/quartet.json").read_text())
        cfg["perturbed_phase_m"]=cfg["baseline_phase_m"]
        (work/"replay/no-change.json").write_text(json.dumps(cfg),encoding="utf8")
        run("-m","experiments.run","quartet","--config","replay/no-change.json","--out","replay/no-change")
        control=json.loads((work/"replay/no-change/cost_contrasts.json").read_text())
        assert control==dict(field=0, mapping=0, interaction=0, joint=0)
        identity["zero_change_tutorial"]=True
        if native_python:
            run("-m","experiments.pykasso_runner","--out","results/generator_comparison","--smoke","--workers","1",
                interpreter=str(native_python.resolve()))
            identity["native_smoke_cases"]=1
        suite=run("-m","unittest","discover","-s","tests")
        count=int(re.search(rb"Ran (\d+) tests",suite.stderr).group(1))
        for topic in ("synthetic_geology", "reference_validation", "connectivity", "uncertainty_propagation", "geological_bias", "geological_reconstruction", "generator_comparison"):
            run("-m", f"figures.{topic}")
        figures = sorted((work / "figures").glob("figure*.pdf"))
        assert [p.name.split("_", 1)[0] for p in figures] == [f"figure{i}" for i in range(1, 10)]
        assert all(p.read_bytes().startswith(b"%PDF-") for p in figures)
        outputs = work / "figures"
        reference = pd.read_csv(outputs / "table1_reference_validation.csv").set_index("measure")
        assert (reference.observed <= reference.upper_limit).all()
        assert reference.loc["Connectivity mismatches", "sample_size"] == checked["reference_graph_searches"]
        design = pd.read_csv(outputs / "table2_matched_designs.csv").set_index(["experiment", "quantity"])["count"]
        assert design.loc["connectivity", "total_graphs"] == checked["gate_graphs"]
        assert design.loc["terminal_remapping", "core_quartets"] == checked["field_mapping_quartets"]
        assert design.loc["interpretation_bias", "matched_designs"] == checked["fixed_terminal_bias_designs"]
        efficiency = pd.read_csv(outputs / "table3_computational_efficiency.csv").set_index("method")
        np.testing.assert_allclose(efficiency.loc["R4-screen", "speedup"], checked["median_paired_speedup"])
        gates = pd.read_csv(outputs / "table2_algorithm_efficiency.csv").set_index("rule")
        assert gates.loc["R4", "false_connected"] == 28
        costs = pd.read_csv(outputs / "figure7_case_values.csv").set_index("geology")
        assert costs.cost_change_pct.round(2).to_dict() == {"Reference": 7.75, "Bias": -0.68}
        return dict(status="passed", **identity, manifest_files=len(hashes), validated_claims=checked,
                    tests_run=count, example_paths_matched=4, rebuilt_figures=len(figures), main_tables=3,
                    additional_tables=["table2_algorithm_efficiency.csv", "figure7_case_values.csv"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--claims", action="store_true", help="Check the distributed scientific results")
    group.add_argument("--repository", type=Path, help="Verify and replay a checkout with SHA256SUMS")
    parser.add_argument("--native-python", type=Path, help="Include one native pyKasso case")
    parser.add_argument("--report", type=Path, help="Save the verification report as JSON")
    args = parser.parse_args()
    report = claims(ROOT) if args.claims else validate(args.repository, args.native_python)
    output = json.dumps(report, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + chr(10), encoding="utf8")
    print(output)
