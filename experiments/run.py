"""Run the inherited synthetic regression matrix or a seeded four-configuration example."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analysis.quartet import contrasts
from costfields.barrier_integration import estimate
from experiments.folded_sampling import sampling
from geology.slab import Slab
from metrics.record import COLUMNS, measure
from reference.clipping import weak_fraction
from routing.lazy import shortest_path
from routing.lattice import Lattice
from terminals.mapping import map_pair

ROOT = Path(__file__).resolve().parents[1]


def grid_for(config, spacing):
    dz = spacing*config["vertical_to_horizontal"]
    return Lattice(config["bounds_m"], (spacing, spacing, dz))


def prepare(grid, config, model, phase):
    slab = Slab(model["thickness_z_m"], model["slope"], model["throw_m"], phase,
                config["fault_x_m"], config["window_center_m"], model["radius_m"])
    fraction = np.zeros(len(grid.length))
    if slab.h:
        for start in range(0, len(fraction), 4096):
            ix = slice(start, start+4096)
            fraction[ix], _ = estimate(slab, grid.a[ix], grid.b[ix], config["subintervals"])
    weak = slab.weak_nodes(grid.xyz)
    approx = (weak[grid.left].astype(float)+weak[grid.right])*0.5
    exact = weak_fraction(slab, grid.a, grid.b)
    narrow = slab.zero_width_contact(grid.a, grid.b, config["min_overlap_m"])
    return slab, fraction, approx, exact, narrow


def noise_multiplier(grid, config):
    amplitude = config["noise_amplitude"]
    if not 0 <= amplitude < 1:
        raise ValueError("Require 0 <= noise amplitude < 1")
    if amplitude == 0:
        return 1.
    rng = np.random.default_rng(config["field_seed"])
    directions = rng.normal(size=(3, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    angles = rng.uniform(0, 2*np.pi, size=3)
    mid = (grid.a + grid.b)/2
    waves = np.cos((2*np.pi/config["wavelength_m"])*(mid@directions.T) + angles)
    return 1 + amplitude*waves.mean(axis=1)


def run_route(grid, config, prepared, noise, terminals, rule, identity):
    slab, fraction, endpoint_fraction, exact, narrow = prepared
    if rule not in ("R0", "R4", "R0_seal", "R5_seal"):
        raise ValueError(f"Unknown rule {rule}")
    portion = endpoint_fraction if rule.startswith("R0") else fraction
    with measure() as resource:
        contrast = config["weak_cost"]-config["carbonate_cost"]
        weights = grid.length*(config["carbonate_cost"] + contrast*portion)*noise
        if rule.endswith("_seal"):
            weights[portion >= 1e-10] = np.inf
        if rule == "R5_seal":
            weights[narrow] = np.inf
        if config.get("search", "full") == "lazy":
            floor = min(config["carbonate_cost"], config["weak_cost"])*(1-config["noise_amplitude"])
            # Prices are precomputed in this harness to allow a matched solver comparison.
            lower = np.nextafter(grid.length*floor, 0.)
            nodes, cost, _ = shortest_path(grid, lower, lambda ids: weights[ids], *terminals)
        elif config.get("search", "full") == "full":
            nodes, cost = grid.route(weights, *terminals)
        else:
            raise ValueError("search must be full or lazy")
        length = weak_m = charged_m = signature = None
        missed = False
        if nodes is not None:
            ids = grid.edge_ids(nodes)
            lengths = grid.length[ids]
            length = lengths.sum()
            # Evaluate the selected path in traversal order as in the archived clipping test.
            weak_m = lengths @ weak_fraction(slab, grid.xyz[nodes[:-1]], grid.xyz[nodes[1:]])
            if config["noise_amplitude"] == 0 and contrast != 0:
                charged_m = (cost-config["carbonate_cost"]*length)/contrast
            missed = bool(((lengths*exact[ids] > .05) & (lengths*portion[ids] < 1e-8)).any())
            signature = sha256(nodes.astype("<i8").tobytes()).hexdigest()
    return dict(**identity, routing_rule=rule, connected=nodes is not None, path_cost=cost,
                network_length=length, weak_length=weak_m, **resource,
                charged_weak_m=charged_m, unpriced_weak_path=missed, path_sha256=signature,
                inlet_node=terminals[0], outlet_node=terminals[1])


def identity(config, model, phase, spacing, configuration):
    return dict(geometry_id=model["id"], concept_id="as_defined",
                perturbation_id=f"vertical_shift_{phase:g}m",
                grid_id=f"axis_xyz_{spacing:g}x{spacing:g}x{spacing*config['vertical_to_horizontal']:g}_local",
                endpoint_id=config["endpoint_id"], field_seed=config["field_seed"],
                configuration=configuration)


def regression(config):
    rows = []
    for spacing in config["horizontal_step_m"]:
        grid = grid_for(config, spacing)
        terminals = map_pair(grid, config, 0)
        noise = noise_multiplier(grid, config)
        for model in config["models"]:
            for phase in config["phases_m"]:
                data = prepare(grid, config, model, phase)
                err = np.max(grid.length*np.abs(data[1]-data[3]))
                for rule in config["rules"]:
                    key = identity(config, model, phase, spacing, "C00")
                    rows.append(run_route(grid, config, data, noise, terminals, rule, key) |
                                dict(grid_m=spacing, phase_m=phase, max_edge_error_m=err))
    return pd.DataFrame(rows)


def quartet(config):
    spacing = config["horizontal_step_m"]
    grid = grid_for(config, spacing)
    noise = noise_multiplier(grid, config)
    base, perturbed = config["baseline_phase_m"], config["perturbed_phase_m"]
    fields = [prepare(grid, config, config["model"], phase) for phase in (base, perturbed)]
    pairs = [map_pair(grid, config, shift) for shift in (0, perturbed-base)]
    rows = []
    for f, m in [(0,0), (1,0), (0,1), (1,1)]:
        key = identity(config, config["model"], perturbed-base, spacing, f"C{f}{m}")
        rows.append(run_route(grid, config, fields[f], noise, pairs[m], config["routing_rule"], key)
                    | dict(field_phase_m=[base, perturbed][f], mapping_shift_m=[0, perturbed-base][m]))
    return pd.DataFrame(rows)


def write_run(mode, config_path, output):
    config = json.loads(config_path.read_text(encoding="utf8"))
    data = regression(config) if mode == "regression" else quartet(config)
    if data.duplicated(COLUMNS[:8]).any():
        raise ValueError("Nonunique experiment keys")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        data[COLUMNS + [c for c in data if c not in COLUMNS]].to_csv(stage/"records.csv", index=False)
        (stage/"config.json").write_text(json.dumps(config, indent=2)+"\n", encoding="utf8")
        if mode == "regression":
            sampling().to_csv(stage/"sampling.csv", index=False)
        else:
            summary = contrasts(data.set_index("configuration").path_cost) if data.connected.all() else None
            (stage/"cost_contrasts.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf8")
        for file in stage.iterdir():
            file.replace(output/file.name)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["regression", "quartet"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    table = write_run(args.mode, args.config or ROOT/"configs"/(args.mode+".json"), args.out)
    print(f"{len(table)} records; {table.connected.sum()} connected; {args.out.resolve()}")
