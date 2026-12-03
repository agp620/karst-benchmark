"""Vary the elevation penalty in the original matched R4 routing experiment."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analysis.uncertainty_propagation import decompose
from experiments.uncertainty_propagation import DESIGN, OUT, experiment
from geology.synthetic_models import load_models


def run(out):
    cfg = json.loads(DESIGN.read_text()) | {"rules": ["R4"]}
    geology, models = load_models()
    nominal = geology["cost"]["elevation_penalty_per_m"]
    keys = ["geometry_id", "perturbation_id", "endpoint_id", "field_seed", "feedback"]
    values = ["field", "mapping", "dominance"]
    original = pd.read_csv(OUT / "quartets.csv").query(
        "panel == 'core' and routing_rule == 'R4' and moved and metric == 'occupied_distance'"
    ).set_index(keys).sort_index()

    frames = []
    for scale in (0, 0.5, 1, 2):
        coefficient = scale * nominal
        parameters = geology | {"cost": geology["cost"] | {"elevation_penalty_per_m": coefficient}}
        for name in cfg["components"]:
            rows, _, _, _ = experiment(cfg, parameters, models[name], "core")
            contrasts = decompose(pd.DataFrame(rows), cfg["dominance_tolerance"])
            remapped = contrasts.query("moved and metric == 'occupied_distance'").copy()
            paired = remapped.set_index(keys).sort_index()
            reference = original.loc[[name]]
            pd.testing.assert_index_equal(paired.index, reference.index)
            if scale == 1:
                pd.testing.assert_frame_equal(paired[values], reference[values], atol=1e-12, rtol=0)
            if scale == 0:
                fixed = paired.xs("fixed", level="feedback")
                updated = paired.xs("updated", level="feedback")
                np.testing.assert_array_equal(fixed[values], updated[values])
            frames.append(remapped[keys + values].assign(elevation_penalty_per_m=coefficient))
        print(f"Checked elevation penalty {coefficient:g} per meter", flush=True)
    result = pd.concat(frames, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    name = "elevation_sensitivity.csv"
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / name
        result.to_csv(staged, index=False)
        staged.replace(out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT.parent / "diagnostics")
    run(parser.parse_args().out)
