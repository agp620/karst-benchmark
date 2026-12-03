"""Fixed-terminal, paired conceptual geology and routing experiment."""
import argparse
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from costfields.cost_model import CostField
from costfields.planar_integration import evaluate, prices
from costfields.continuous_terms import certify_floor, noise_average
from experiments.connectivity import grids, support
from experiments.uncertainty_propagation import mapped
from geology.synthetic_models import CONFIG, load_models
from geology.perturbations import HORIZON_ATOL, weak_nodes
from metrics.spatial_distances import Supports, distances
from metrics.record import measure
from reference.planar_paths import exact_edges

ROOT = CONFIG.parents[1]
DESIGN = ROOT/"configs/geological_bias.json"
OUT = ROOT/"results/geological_bias"


def designs():
    cfg = json.loads(DESIGN.read_text())
    return cfg, json.loads((DESIGN.parent/cfg["propagation_design"]).read_text())


def variants(cfg):
    geo, models = load_models()
    specs = deepcopy(geo["models"])
    for name, spec in cfg["derived"].items():
        parent = spec["base"]
        base = models[parent]
        desc = deepcopy(specs[parent])
        if "windows" in spec:
            assert spec["windows"] == []
            base = replace(base,beds=(replace(base.beds[0], windows=()),))
            desc["layers"][0]["windows"] = []
        else:
            base = replace(base,faults=(replace(base.faults[0],throw_m=spec["throw_m"]),))
            desc["faults"][0]["throw_m"] = spec["throw_m"]
        models[name], specs[name] = base, desc
    return geo["cost"], models, specs


def quadrature_noise(field, ref, n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    result = np.zeros(len(ref.length))
    for t, w in zip((1+nodes)/2, weights/2):
        result += w*field.noise(ref.a+(ref.b-ref.a)*t)
    return result


def kernels(m, spec, grid, ref, order, cfg):
    exact, gate = exact_edges(spec,m.anchor,ref.a,ref.b,horizon_atol=HORIZON_ATOL)
    length, permit = evaluate(m,grid.a,grid.b,cfg["subintervals"],horizon_atol=HORIZON_ATOL)
    np.testing.assert_allclose(length,exact[order],rtol=0,atol=1e-8)
    labels = weak_nodes(m,grid.xyz) if m.beds else np.zeros(len(grid.xyz),bool)
    sampled = grid.length*(labels[grid.left].astype(float)+labels[grid.right])/2
    supported = support(m,grid,length,permit,cfg["r5_support_m"],cfg["subintervals"],
                        dict(point_queries=0,edge_queries=0)) if m.beds else permit
    return {"Rref":(exact,gate), "R0d":(sampled,np.ones_like(permit)),
            "R4":(length,permit), "R5":(length,supported)}, labels


def classify_reach(observed, reference):
    if observed and reference:
        return "both_connected"
    if observed:
        return "false_connection"
    return "missed_connection" if reference else "both_disconnected"


def run(out):
    cfg, prior = designs()
    params, models, specs = variants(cfg)
    assert cfg["cost_level"]=="L1"
    grid, ref, order = grids(tuple(map(tuple,prior["bounds_m"])),tuple(prior["core_step_m"]),0,cfg["neighbors"])
    metric = Supports(grid,prior["bounds_m"],prior["buffer_radius_m"],prior["buffer_sample_step_m"],prior["p90_step_m"])
    model_ids = sorted({c[k] for c in cfg["cases"] for k in ("truth","biased")})
    geom, labels = {}, {}
    for name in model_ids:
        geom[name], labels[name] = kernels(models[name],specs[name],grid,ref,order,cfg)
    geometry_rows = []
    noise = {}
    for seed in prior["seeds"]:
        field = CostField(models["S1"], params|{"seed":seed})
        lower = certify_floor(field,prior["bounds_m"])
        node = field.noise(grid.xyz)
        endmean = (node[grid.left]+node[grid.right])/2
        integral = noise_average(field,grid.a,grid.b)
        independent = quadrature_noise(field,ref,cfg["reference_quadrature_order"])
        err = np.max(abs(independent[order]-integral))
        np.testing.assert_allclose(independent[order],integral,rtol=0,atol=1e-11)
        noise[seed] = dict(Rref=independent,R0d=endmean,R4=integral,R5=integral)
        geometry_rows.append(dict(field_seed=seed,unit_cost_lower_bound=lower,
                                  max_noise_mean_difference=err,edges=len(order),nodes=len(grid.xyz)))

    @lru_cache(None)
    def weights(name,seed,regime,rule):
        length,gate = geom[name][rule]
        graph_length = ref.length if rule=="Rref" else grid.length
        barrier = np.inf if regime=="sealed" else params["weak"]
        base = prices(graph_length,length,gate,params["carbonate"],barrier,rule in ("Rref","R5"))
        return base+params["sigma"]*graph_length*noise[seed][rule]

    @lru_cache(None)
    def reference_weights(name,seed,regime):
        return weights(name,seed,regime,"Rref")[order]

    performance={}

    @lru_cache(None)
    def solve(name,seed,regime,rule,i,o):
        costs = weights(name,seed,regime,rule)
        with measure() as resources:
            if rule=="Rref":
                line,cost = ref.solve(costs,grid.xyz[i],grid.xyz[o])
            else:
                line,cost = grid.route(costs,i,o)
        performance[name,seed,regime,rule,i,o]=resources
        return (tuple(int(n) for n in line),float(cost)) if line is not None else (None,np.nan)

    @lru_cache(None)
    def shape(lines):
        return metric.describe([np.asarray(line) for line in lines])

    @lru_cache(None)
    def edge_ids(line):
        return grid.edge_ids(np.asarray(line))

    @lru_cache(None)
    def distance_vectors(name,seed,ids):
        cost = reference_weights(name,seed,"finite")
        ok = np.isfinite(cost)
        a,b,w = grid.left[ok],grid.right[ok],cost[ok]
        graph = csr_matrix((np.tile(w,2),(np.r_[a,b],np.r_[b,a])),shape=(len(grid.xyz),)*2)
        return dijkstra(graph,indices=list(ids))

    def exposure(case,seed,ids,baselines):
        star, biased = case["truth"], case["biased"]
        wa, wb = (reference_weights(m,seed,"finite") for m in (star,biased))
        both = np.isfinite(wa)&np.isfinite(wb)
        footprint = np.isfinite(wa)!=np.isfinite(wb)
        footprint[both] = abs(wa[both]-wb[both])>1e-8
        # Smallest reference cost via each affected edge in either direction.
        a,b = grid.left[footprint],grid.right[footprint]
        source_dist = distance_vectors(star,seed,ids)
        minimum = np.inf
        path_count = 0
        biased_count = 0
        base_in_biased = biased_in_biased = biased_in_truth = 0.
        for j,(line,cost) in enumerate(baselines):
            np.testing.assert_allclose(source_dist[j,ids[-1]],cost,rtol=1e-10)
            path_count += np.count_nonzero(footprint[edge_ids(line)])
            alternative, own_cost = solve(biased,seed,"finite","Rref",ids[j],ids[-1])
            alternate_edges = edge_ids(alternative)
            biased_count += np.count_nonzero(footprint[alternate_edges])
            base_in_biased += wb[edge_ids(line)].sum()
            biased_in_biased += own_cost
            biased_in_truth += wa[alternate_edges].sum()
            forced = wa[footprint]+np.minimum(source_dist[j,a]+source_dist[-1,b],source_dist[j,b]+source_dist[-1,a])
            minimum = min(minimum,forced.min()/cost-1.)
        category = "reference_path" if path_count else ("competitive_only" if minimum<=cfg["competition_relative_band"]+1e-10 else "outside_band")
        return dict(exposure=category,changed_edges=int(footprint.sum()),affected_reference_traversals=path_count,
                    affected_biased_traversals=biased_count,minimum_relative_detour=max(0.,minimum),
                    baseline_cost_on_biased=base_in_biased,alternative_cost_on_biased=biased_in_biased,
                    alternative_cost_on_truth=biased_in_truth,baseline_cost_on_truth=sum(c for _,c in baselines))

    networks, routes, terminals, locality, archive = [], [], [], [], {}
    for case in cfg["cases"]:
        star, biased = case["truth"], case["biased"]
        true_weak = geom[star]["Rref"][0][order]
        for group, desc in prior["groups"].items():
            ids = mapped(grid,models[star],np.array(desc["sites"],float),prior)
            for j,n in enumerate(ids):
                terminals.append(dict(**case,endpoint_id=group,site=j,node=n,xyz=json.dumps(grid.xyz[n].tolist()),
                                      in_biased_weak=labels[biased][n]))
            for seed in prior["seeds"]:
                pair = dict(**case,endpoint_id=group,field_seed=seed)
                for regime in cfg["regimes"]:
                    base = [solve(star,seed,regime,"Rref",i,ids[-1]) for i in ids[:-1]]
                    base_lines = tuple(line for line,_ in base)
                    ref_count = sum(line is not None for line in base_lines)
                    optimum = sum(cost for _,cost in base)
                    truth_weights = reference_weights(star,seed,regime)
                    if regime=="finite":
                        locality.append(pair|exposure(case,seed,ids,base))
                    for geology,name in (("truth",star),("biased",biased)):
                        own_exact = reference_weights(name,seed,regime)
                        own_optimum = sum(solve(name,seed,regime,"Rref",i,ids[-1])[1] for i in ids[:-1])
                        own_weak = geom[name]["Rref"][0][order]
                        for rule in cfg["rules"]:
                            key = pair|dict(regime=regime,geology=geology,model=name,routing_rule=rule)
                            solved = [solve(name,seed,regime,rule,i,ids[-1]) for i in ids[:-1]]
                            lines = tuple(line for line,_ in solved)
                            payload = json.dumps(lines,separators=(",",":"))
                            fingerprint = hashlib.sha256(payload.encode()).hexdigest()
                            archive[fingerprint] = lines
                            audits = []
                            for j,((line,cost),(best,best_cost)) in enumerate(zip(solved,base)):
                                audit = truth_weights[edge_ids(line)].sum() if line is not None else np.nan
                                valid = np.isfinite(audit)
                                if valid:
                                    assert best is not None and audit>=best_cost-1e-8
                                audits.append(audit)
                                routes.append(key|dict(inlet=j,start=ids[j],outlet=ids[-1],path_id=fingerprint,
                                    connected=line is not None,reference_connected=best is not None,
                                    reference_invalid=line is not None and not valid, own_cost=cost,
                                    reference_optimum=best_cost,reference_cost=audit if valid else np.nan,
                                    regret=audit/best_cost-1 if valid else np.nan))
                            nconnected = sum(line is not None for line in lines)
                            complete = nconnected==len(lines)
                            valid = complete and all(np.isfinite(audits))
                            node=buffer=p90=length=weak=model_weak=shared=model_cost=np.nan
                            if complete:
                                net = shape(lines)
                                length,shared = net["length"],net["shared"]
                                weak = true_weak[net["ids"]].sum()
                                model_weak = own_weak[net["ids"]].sum()
                                model_cost = sum(own_exact[edge_ids(line)].sum() for line in lines)
                                if ref_count==len(lines):
                                    node,buffer,p90 = distances(net,shape(base_lines)) if lines!=base_lines else (0.,0.,0.)
                            ref_cost = sum(audits) if valid else np.nan
                            measured=[performance[name,seed,regime,rule,i,ids[-1]] for i in ids[:-1]]
                            networks.append(key|dict(geometry_id=star,concept_id=name,perturbation_id=case["variant"],
                                grid_id="x".join(map(str,prior["core_step_m"]))+"_p0_n"+str(cfg["neighbors"]),
                                configuration=f"C{int(geology=='biased')}{int(rule!='Rref')}",
                                weak_length=model_weak,runtime=sum(v["runtime"] for v in measured),
                                peak_memory=max(v["peak_memory"] for v in measured),
                                path_id=fingerprint,connected=complete,connected_inlets=nconnected,
                                reference_connected=ref_count==len(lines),reference_connected_inlets=ref_count,
                                reach_class=classify_reach(complete,ref_count==len(lines)),
                                reference_invalid=any(np.isinf(audits)),reference_feasible=valid,
                                path_cost=sum(cost for _,cost in solved) if complete else np.nan,
                                model_reference_cost=model_cost if np.isfinite(model_cost) else np.nan,
                                model_reference_optimum=own_optimum,model_weak_m=model_weak,
                                reference_cost=ref_cost,reference_optimum=optimum,regret=ref_cost/optimum-1 if valid else np.nan,
                                node_distance=node,buffer_distance=buffer,p90_m=p90,network_length=length,
                                truth_weak_m=weak,shared_fraction=shared))
        print(case["variant"],len(networks),flush=True)
    out.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage=Path(temp)
        for name,rows in [("records",networks),("routes",routes),("terminals",terminals),
                          ("exposure",locality),("edge_audit",geometry_rows)]:
            pd.DataFrame(rows).to_csv(stage/(name+".csv"),index=False)
        with gzip.open(stage/"paths.json.gz","wt",encoding="utf8") as f:
            json.dump(archive,f,separators=(",",":"))
        for file in stage.iterdir():
            file.replace(out/file.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    run(parser.parse_args().out)
