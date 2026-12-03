"""Partition wall time in a paired replay of the full and screened R4 searches."""
import argparse
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import generator_comparison, routing_efficiency as efficiency
from experiments.connectivity import grids
from experiments.comparison_design import OUT, setup


def profiled_timing(rule, *args):
    seconds = dict(field_bound=0., interface_integration=0., graph=0., screening=0.)

    def timed(function, stage):
        @wraps(function)
        def wrapper(*args, **kwargs):
            start = perf_counter()
            result = function(*args, **kwargs)
            seconds[stage] += perf_counter() - start
            return result
        return wrapper

    # The screen calls both the graph and integration routines. Subtract their
    # nested time to leave incumbent handling, edge bounds and mask construction.
    screen = efficiency.screened
    def timed_screen(*args, **kwargs):
        nested_before = seconds["graph"] + seconds["interface_integration"]
        start = perf_counter()
        result = screen(*args, **kwargs)
        elapsed = perf_counter() - start
        nested = seconds["graph"] + seconds["interface_integration"] - nested_before
        seconds["screening"] += elapsed - nested
        return result

    with ExitStack() as hooks:
        for owner, name, stage in (
            (efficiency, "noise_average", "field_bound"),
            (efficiency, "integrate", "interface_integration"),
            (generator_comparison, "graph_matrix", "graph"),
            (generator_comparison.GraphDistances, "_tree", "graph"),
        ):
            hooks.enter_context(patch.object(owner, name, timed(getattr(owner, name), stage)))
        hooks.enter_context(patch.object(efficiency, "screened", timed_screen))
        paths, stats = efficiency.timing(rule, *args)
    seconds["other"] = stats["runtime"] - sum(seconds.values())
    assert min(seconds.values()) >= 0
    return sum(cost for _, cost in paths), stats, seconds


def run(out):
    cfg, geology, grid, models, _, jobs = setup()
    _, ref, order = grids(tuple(map(tuple, cfg["bounds_m"])), tuple(cfg["step_m"]), 0, 26)
    archived = pd.read_csv(OUT / "routing_performance.csv").set_index(
        ["geometry_id", "endpoint_id", "rule", "repeat"]
    )
    seed = cfg["field_seeds"][0]
    rules = ["R4-full", "R4-screen"]
    rows = []
    for job in jobs:
        if (job["field_seed"] != seed or job["configuration"] != "C00"
                or job["perturbation_id"] != "shift" or job["endpoint_id"] not in cfg["efficiency_groups"]):
            continue
        model = models[job["model"]]
        for repeat in range(cfg["efficiency_repeats"]):
            for rule in (rules if repeat % 2 == 0 else reversed(rules)):
                cost, stats, stages = profiled_timing(
                    rule, model, grid, ref, order, job["ends"], geology["cost"], seed, cfg
                )
                ident = (model.name, job["endpoint_id"], rule, repeat)
                original = archived.loc[ident]
                np.testing.assert_allclose(cost, original.own_cost, atol=1e-8, rtol=0)
                assert stats["edge_queries"] == original.edge_queries
                rows.append(dict(geometry_id=model.name, endpoint_id=job["endpoint_id"], rule=rule,
                                 repeat=repeat, runtime=stats["runtime"], edge_queries=stats["edge_queries"],
                                 own_cost=cost, **stages))
    frame = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    filename = "timing_components.csv"
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / filename
        frame.to_csv(staged, index=False)
        staged.replace(out / filename)
    print(f"Validated {len(frame)} component-timed runs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT.parent / "diagnostics")
    run(parser.parse_args().out)
