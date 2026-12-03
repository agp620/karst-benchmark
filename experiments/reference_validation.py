"""Run the three independent reference validation controls on frozen local complete lattices."""
import argparse
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from costfields.planar_integration import evaluate, prices
from geology.synthetic_models import CONFIG, Fault, Window, load_models
from reference.planar_paths import ReferenceGraph, continuous, exact_edges
from routing.lattice import Lattice
from routing.lazy import shortest_path
from metrics.record import measure

ROOT = CONFIG.parents[1]
DESIGN = ROOT/"configs/reference_validation.json"
OUT = ROOT/"results/reference_validation"


def variant(case, model, spec):
    spec = copy.deepcopy(spec)
    if "window" in case:
        w = Window(*case["window"])
        model = replace(model,beds=(replace(model.beds[0],windows=(w,)),))
        spec["layers"][0]["windows"] = [vars(w)]
    if "fault" in case:
        f = Fault(*case["fault"])
        model = replace(model,faults=(f,))
        spec["faults"] = [vars(f)]
    return model,spec


def probe_edges(cfg, geocfg, models):
    rng = np.random.default_rng(cfg["seed"])
    lo,hi = np.array(cfg["bounds_m"]).T
    a,b = rng.uniform(lo,hi,(2,cfg["random_edges_per_model"],3))
    # Deliberately include exact tangency, a circular chord, a boundary-parallel
    # line, a near-tangent chord, a vertical ray on the wall and a zero-length touch.
    extra = np.array([[[1200,1250,300],[1800,1250,300]],[[1200,1000,300],[1800,1000,300]],
                      [[1200,1000,312.5],[1800,1000,312.5]],[[1200,1249.999,300],[1800,1249.999,300]],
                      [[1750,1000,200],[1750,1000,400]],[[1500,1000,300],[1500,1000,300]],
                      [[1490,1000,287.5],[1490,1000,400]]],dtype=float)
    a,b = np.vstack([a,extra[:,0]]),np.vstack([b,extra[:,1]])
    rows = []
    for key in ["S0","S1","S2","S3","S4"]:
        model,spec = models[key],geocfg["models"][key]
        truth,admit = exact_edges(spec,model.anchor,a,b)
        for direction,start,end in [("forward",a,b),("reverse",b,a)]:
            measured,gate = evaluate(model,start,end,cfg["subintervals"])
            np.testing.assert_array_equal(admit,gate)
            for i,(w,v) in enumerate(zip(truth,measured)):
                rows.append(dict(model=key,edge=i,direction=direction,reference_weak_m=w,
                                 integrated_weak_m=v,error_m=abs(w-v)))
    panel = pd.DataFrame(rows)
    assert panel.error_m.max() <= cfg["limits"]["weak_length_m"]
    return panel


def run(out=OUT):
    cfg = json.loads(DESIGN.read_text())
    geocfg,models = load_models()
    limits = cfg["limits"]
    carbonate,weak = (cfg["materials"][k] for k in ("carbonate","weak"))
    probes = probe_edges(cfg,geocfg,models)
    records,edge_checks,continuous_rows,paths = [],[],[],[]
    for case in cfg["cases"]:
        key = case["model"]
        model,spec = variant(case,models[key],geocfg["models"][key])
        for step in cfg["steps_m"]:
            grid = Lattice(cfg["bounds_m"],step)
            ref = ReferenceGraph(cfg["bounds_m"],step,spec,model.anchor)
            # Align identities only after independently enumerating all neighbours.
            rid = {tuple(pair):j for j,pair in enumerate(ref.edges)}
            order = [rid[(a,b)] for a,b in zip(grid.left,grid.right)]
            assert len(order)==len(rid)==len(set(order))
            np.testing.assert_array_equal(grid.xyz,ref.xyz)
            exact,permit = ref.weak[order],ref.permit[order]
            v,g = evaluate(model,grid.a,grid.b,cfg["subintervals"])
            np.testing.assert_array_equal(permit,g)
            error = np.abs(v-exact)
            edgecost = prices(grid.length,v,g,carbonate,weak,False)
            cost_error = np.abs(edgecost-ref.costs(carbonate,weak,False)[order])
            assert error.max()<=limits["weak_length_m"] and cost_error.max()<=limits["edge_cost_abs"]
            edge_checks.append(dict(case=case["id"],dx_m=step[0],edges=len(error),
                                    max_weak_error_m=error.max(),max_edge_cost_error=cost_error.max()))
            source,target = [int(np.flatnonzero((grid.xyz==case[tag]).all(1)).item()) for tag in ["start","end"]]
            for rule,seal,gate in [("R4",False,False),("R5",False,True),("R4_seal",True,False),("R5_seal",True,True)]:
                weak_cost = np.inf if seal else weak
                refweights = ref.costs(carbonate,weak_cost,gate)
                rpath,optimal = ref.solve(refweights,case["start"],case["end"])
                weights = prices(grid.length,v,g,carbonate,weak_cost,gate)
                np.testing.assert_array_equal(np.isfinite(weights),np.isfinite(refweights[order]))
                lower = np.nextafter(grid.length*min(carbonate,weak_cost),0.)
                assert (lower<=weights).all() and (lower<=refweights[order]+1e-12).all()
                def on_demand(ids):
                    portions,geom = evaluate(model,grid.a[ids],grid.b[ids],cfg["subintervals"])
                    return prices(grid.length[ids],portions,geom,carbonate,weak_cost,gate)
                with measure() as resources:
                    audit = {}
                    route,value,used = shortest_path(grid,lower,on_demand,source,target,screen=True,audit=audit)
                assert len(used) == len(np.unique(used)) and ((used >= 0) & (used < len(weights))).all()
                assert (route is not None)==(rpath is not None)
                # Unscreened comparison on the identical price array isolates the pruning change.
                plain,plain_value,_ = shortest_path(grid,lower,lambda ids:weights[ids],source,target)
                assert (plain is None)==(route is None)
                rel = length = actual_weak = signature = None
                if route is not None:
                    ids = grid.edge_ids(route)
                    assert np.isin(ids, used).all(), "The final route includes an unevaluated edge"
                    assert route[0]==source and route[-1]==target
                    rel = abs(value-optimal)/optimal
                    assert rel<=limits["minimum_cost_rtol"]
                    np.testing.assert_allclose([plain_value,refweights[np.array(order)[ids]].sum()],
                                               optimal,rtol=limits["minimum_cost_rtol"],atol=0)
                    actual_weak = exact[ids].sum()
                    length = grid.length[ids].sum()
                    if seal:
                        assert actual_weak==0
                    signature = hashlib.sha256(route.astype("<i8").tobytes()).hexdigest()
                grid_id = "x".join(f"{s:g}" for s in step)
                records.append(dict(geometry_id=key,concept_id="as_defined",perturbation_id=case["id"],
                                    grid_id=grid_id,endpoint_id=case["id"],field_seed=0,routing_rule=rule,
                                    configuration="C00",connected=route is not None,path_cost=value,
                                    network_length=length,weak_length=actual_weak,**resources,
                                    reference_connected=rpath is not None,
                                    reference_cost=optimal if rpath is not None else None,
                                    relative_error=rel,path_sha256=signature,evaluated=len(used),
                                    pruned=audit["pruned_edges"],edges=len(weights)))
                paths.append(dict(case=case["id"],grid=grid_id,rule=rule,
                                  selected=None if route is None else grid.xyz[route].tolist(),
                                  reference=None if rpath is None else ref.xyz[rpath].tolist()))
                if rule=="R4" and key in {"S0","S1","S2"}:
                    pts,price = continuous(spec,model.anchor,case["start"],case["end"],carbonate,weak)
                    box = np.array(cfg["bounds_m"])
                    assert ((pts>=box[:,0]-1e-7)&(pts<=box[:,1]+1e-7)).all()
                    assert value>=price-1e-7
                    paths[-1]["continuous"] = pts.tolist()
                    continuous_rows.append(dict(case=case["id"],dx_m=step[0],graph_cost=value,
                                                continuous_cost=price,excess_pct=100*(value/price-1)))
    frames = dict(probes=probes,edges=pd.DataFrame(edge_checks),graphs=pd.DataFrame(records),
                  continuous=pd.DataFrame(continuous_rows))
    out.mkdir(parents=True,exist_ok=True)
    for key,frame in frames.items():
        frame.to_csv(out/(key+".csv"),index=False)
    (out/"paths.json").write_text(json.dumps(paths,separators=(",",":"),allow_nan=False),encoding="utf8")
    return frames


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    args = parser.parse_args()
    started = perf_counter()
    data = run(args.out)
    print(f"{len(data['graphs'])} matched graph searches; {len(data['probes'])} directed segment checks; {perf_counter()-started:.1f} seconds")
