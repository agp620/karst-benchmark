"""Rebuild the earlier multi-inlet synthetic network controls using local coordinates."""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.graph import MCP_Geometric

from geology.slab import Slab
from metrics.network import network_geometry
from metrics.record import COLUMNS, measure
from reference.clipping import weak_fraction

ROOT = Path(__file__).resolve().parents[1]


def trace(cost, axes, spacing, sites, penalty):
    outlet, *inlets = map(tuple, sites)
    x, y, z = axes
    paths, values = [], []
    for inlet in inlets:
        d1 = np.hypot(x[:,None]-x[inlet[0]],y[None,:]-y[inlet[1]])
        d2 = np.hypot(x[:,None]-x[outlet[0]],y[None,:]-y[outlet[1]])
        target = z[inlet[2]]+(z[outlet[2]]-z[inlet[2]])*(d1/np.maximum(d1+d2,1.))
        extra = penalty*abs(z[None,None,:]-target[:,:,None])
        solver = MCP_Geometric(cost+extra.astype(np.float32), sampling=tuple(spacing), fully_connected=True)
        distance, _ = solver.find_costs(starts=[outlet], ends=[inlet])
        if not np.isfinite(distance[inlet]):
            raise ValueError("The finite-cost connected control has an unreachable inlet")
        paths.append([list(map(int,node)) for node in reversed(solver.traceback(inlet))])
        values.append(float(distance[inlet]))
    return paths, values


def run(config):
    shape = tuple(config["shape"])
    spacing = np.asarray(config["spacing_m"], dtype=float)
    axes = [np.arange(n)*d for n,d in zip(shape,spacing)]
    x,y,z = np.meshgrid(*axes,indexing="ij",sparse=True)
    noise = {}
    for field, seed in config["seeds"].items():
        rng = np.random.default_rng(seed)
        smoothed = gaussian_filter(rng.standard_normal(shape,dtype=np.float32), config["sigma_cells"],mode="reflect")
        noise[field] = (smoothed-smoothed.mean())/smoothed.std()
    uniform = {}
    for group, sites in config["groups"].items():
        out, *entries = map(tuple, sites)
        solver = MCP_Geometric(np.ones(shape),sampling=tuple(spacing),fully_connected=True)
        solver.find_costs(starts=[out],ends=entries)
        uniform[group] = network_geometry([solver.traceback(e) for e in entries],shape,spacing)[-1]["length_m"]
    rows, traces = [], []
    for name, (h, radius, throw) in config["models"].items():
        center = config["window_center_m"]
        level = config["base_z_m"]+(x>=config["fault_x_m"])*throw
        window = ((x-center[0])**2+(y-center[1])**2 <= radius**2) & bool(radius)
        weak = np.broadcast_to((abs(z-level)<h/2) & ~window,shape)
        # Signed local roles separate the two carbonate units. Zero marks the weak unit.
        roles = np.broadcast_to(np.where(weak,0,np.where(z>=level,1,-1)) if h else 1,shape)
        slab = Slab(h,0,throw,config["base_z_m"],config["fault_x_m"],center,radius)
        for group, sites in config["groups"].items():
            for field, values in noise.items():
                with measure() as resources:
                    cost = np.maximum(np.where(weak,float(config["weak_cost"]),float(config["carbonate_cost"]))+
                                      config["noise_amplitude"]*values,config["cost_floor"])
                    paths, prices = trace(cost, axes, spacing, sites, config["vertical_penalty_per_m"])
                    a,b,start,end,lengths,stats = network_geometry(paths,shape,spacing)
                    labels = [roles[tuple(np.asarray(line).T)] for line in paths]
                    endpoint_fraction = (weak.ravel()[a].astype(float)+weak.ravel()[b])*0.5
                    weak_share = np.sum(lengths*endpoint_fraction)/stats["length_m"]
                    actual = lengths @ weak_fraction(slab,start,end)
                key = dict(model=name,endpoint_group=group,random_field=field)
                rows.append(dict(geometry_id=name,concept_id="as_defined",perturbation_id="baseline",
                                 grid_id="axis_xyz_"+"x".join(f"{v:g}" for v in spacing)+"_local",
                                 endpoint_id=group,field_seed=config["seeds"][field],routing_rule="M1_profile",
                                 configuration="C00",connected=True,path_cost=sum(prices),
                                 network_length=stats["length_m"],weak_length=actual,**resources,**key,**stats,
                                 weak_length_m=weak_share*stats["length_m"],weak_share=weak_share,
                                 direct_paths=sum((abs(np.diff(s))==2).any() for s in labels),
                                 weak_paths=sum((s==0).any() for s in labels),paths=len(paths),
                                 relative_length=stats["length_m"]/uniform[group],mean_cost=np.mean(prices)))
                traces.append(key | dict(paths=paths))
    return pd.DataFrame(rows), traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/network_controls.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    data, paths = run(config)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        stage = Path(tmp)
        data[COLUMNS+[c for c in data if c not in COLUMNS]].to_csv(stage/"records.csv",index=False)
        with gzip.open(stage/"paths.json.gz","wt",encoding="utf8") as stream:
            json.dump(paths,stream,separators=(",",":"))
        (stage/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf8")
        for file in stage.iterdir():
            file.replace(args.out/file.name)
    print(f"{len(data)} networks; {sum(len(t['paths']) for t in paths)} inlet paths")
