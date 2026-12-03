"""Check synthetic geology geometry controls and optionally export node-sampled reference volumes."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from costfields.cost_model import CostField
from geology.synthetic_models import CONFIG, WINDOW_CARBONATE, load_models
from reference.geometry_controls import controls


def measured_width(model, centre, direction, extent):
    """Locate both material switches through a known interior point by bisection."""
    def side(t):
        return 1. if model.weak(centre+t*direction) else -1.
    if side(0)<0 or side(-extent)>0 or side(extent)>0:
        raise ValueError("Geometry control is not bracketed")
    return brentq(side,0,extent,xtol=1e-9) - brentq(side,-extent,0,xtol=1e-9)


def check_geometry(models):
    results = {}
    for key in ("S1","S2","S3","S4"):
        model = models[key]
        expected = controls(model)
        centre = np.array(model.anchor,dtype=float)
        if key in {"S3","S4"}:
            centre[0] = 500.  # An intact, stationary block in both standard models.
        theta, strike = np.deg2rad([model.dip_deg, model.strike_deg])
        direction = np.array([np.sin(theta)*np.cos(strike),-np.sin(theta)*np.sin(strike),np.cos(theta)])
        measured = {}
        measured["normal_thickness_m"] = measured_width(model,centre,direction,150.)
        measured["vertical_thickness_m"] = measured_width(model,centre,np.array([0.,0.,1.]),150.)
        if key == "S3":
            w, = model.beds[0].windows
            def infill(x):
                return 1. if model.units([x,w.y_m,centre[2]])==WINDOW_CARBONATE else -1.
            left = brentq(infill,w.x_m-1.1*w.radius_m,w.x_m)
            right = brentq(infill,w.x_m,w.x_m+1.1*w.radius_m)
            measured["window_diameter_m"] = right-left
            # Midpoint area count is deliberately independent of the analytic disk formula.
            xy = (np.arange(1000)+.5)/1000*(2*w.radius_m)-w.radius_m
            X,Y = np.meshgrid(w.x_m+xy,w.y_m+xy)
            p = np.stack([X,Y,np.full_like(X,centre[2])],axis=-1)
            measured["window_area_m2"] = float((model.units(p)==WINDOW_CARBONATE).sum()*(2*w.radius_m/1000)**2)
        if key == "S4":
            f, = model.faults
            def upper(x):
                return brentq(lambda z: 1 if model.units([x,1000.,z])==2 else -1,200,550)
            measured["vertical_throw_m"] = upper(2500.)-upper(500.)
            # Count contacts independently on either side of the inclined face.
            endpoints = np.linspace(*model.bounds[2],2401)
            z = .5*(endpoints[:-1]+endpoints[1:])
            x = f.x_m-(z-model.anchor[2])/np.tan(np.deg2rad(f.dip_deg))
            cross = np.stack([x,np.full_like(x,1000.),z],axis=-1)
            sides = [model.units(cross+[dx,0,0]) for dx in (-.01,.01)]
            opposite = (np.minimum(*sides)==0)&(np.maximum(*sides)==2)
            span = float(opposite.sum()*(endpoints[1]-endpoints[0]))
            measured["juxtaposed_vertical_span_m"] = span
            trace = np.column_stack([x,z])
            dy = model.bounds[1][1]-model.bounds[1][0]
            measured["juxtaposed_fault_area_m2"] = float(opposite.sum()*np.linalg.norm(trace[1]-trace[0])*dy)
        for name, ref in expected.items():
            np.testing.assert_allclose(measured[name],ref,rtol=2e-4 if name=="window_area_m2" else 1e-8,atol=1e-7)
        results[key] = dict(analytic=expected,measured=measured)
    return results


def verify(export=None):
    cfg, models = load_models()
    result = {"controls":check_geometry(models),"models":{}}
    steps = cfg["grid_steps_m"]
    for key, model in models.items():
        prior = None
        counts, matches = [], []
        for step in steps:
            axes, units = model.sample(step)
            counts.append(units.size)
            if prior is not None:
                indices = []
                for axis,coarse in zip(axes,prior[0]):
                    idx = np.searchsorted(axis,coarse)
                    np.testing.assert_array_equal(axis[idx],coarse)
                    indices.append(idx)
                np.testing.assert_array_equal(units[np.ix_(*indices)],prior[1])
                matches.append(prior[1].size)
            if export is not None:
                export.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(export/f"{key}_h{step[0]:g}m.npz",x_m=axes[0],y_m=axes[1],
                                    z_m=axes[2],unit=units)
            prior = axes, units
        result["models"][key] = dict(nodes_by_grid=counts,shared_node_comparisons=sum(matches),
                                    units_present=np.unique(prior[1]).tolist(),role=model.role)
    payload = {k:cfg[k] for k in ("bounds_m","anchor_m")}
    payload["geometry"] = cfg["models"]["S5"]
    result["S5_geometry_sha256"] = hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    # Recreate the cost setup independently for each sampling call.
    for level in ["L0","L1","L2"]:
        terminals = [[800,1000,200],[2400,1000,400]]
        lines = []
        for step in steps:
            x = models["S4"].axes(step)[0]
            points = np.column_stack([x,np.full_like(x,1000),np.full_like(x,300)])
            lines.append(CostField(models["S4"],cfg["cost"])(points,level,terminals))
        for coarse,fine in zip(lines,lines[1:]):
            np.testing.assert_allclose(coarse,fine[::2],rtol=1e-13,atol=1e-13)
    result["physical_cost_resampling"] = ["L0","L1","L2"]
    result["status"] = "passed"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-grids",type=Path)
    parser.add_argument("--report",type=Path,default=CONFIG.parents[1]/"results/verification/synthetic_geology.json")
    args = parser.parse_args()
    report = verify(args.export_grids)
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Verified six analytic geometries, four spacings, layer/window/fault controls and three cost levels.")
