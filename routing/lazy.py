"""Shortest path on a complete input graph with fixed edge prices available on demand."""
import numpy as np


def shortest_path(graph, lower, evaluate, inlet, outlet, *, screen=False, audit=None):
    """Return nodes, cost and evaluated edge indices. A closed edge costs +infinity.

    graph.route returns a shortest path for its supplied weights. Every provisional
    edge starts at its own admissible lower bound. Replacing prices can only
    increase the optimum. A provisional optimum whose edges are all evaluated is
    feasible at exactly that price, so it attains both bounds on this graph.
    """
    prices = np.array(lower, dtype=float, copy=True)
    known = np.isposinf(prices)
    via = None
    incumbent = np.inf
    if audit is not None:
        audit.update(pruned_edges=0, incumbent=None)
    while True:
        nodes, cost = graph.route(prices, inlet, outlet)
        if nodes is None:
            return None, None, np.flatnonzero(known & np.isfinite(lower))
        route_edges = graph.edge_ids(nodes)
        pending = np.unique(route_edges[~known[route_edges]])
        if not len(pending):
            return nodes, cost, np.flatnonzero(known & np.isfinite(lower))
        values = np.asarray(evaluate(pending), dtype=float)
        if values.shape != pending.shape or np.isnan(values).any() or (values < prices[pending]).any():
            raise ValueError("Evaluated edge weights must meet their declared lower bounds")
        prices[pending] = values
        known[pending] = True
        if screen:
            candidate = prices[route_edges].sum()
            if candidate < incumbent:
                incumbent = candidate
                if via is None:
                    # Euclidean distance times this floor bounds every graph prefix/suffix.
                    floor = np.min(np.asarray(lower)/graph.length)
                    ds = floor*np.linalg.norm(graph.xyz-graph.xyz[inlet],axis=1)
                    dt = floor*np.linalg.norm(graph.xyz-graph.xyz[outlet],axis=1)
                    via = lower + np.minimum(ds[graph.left]+dt[graph.right],ds[graph.right]+dt[graph.left])
                # Keep tied paths and allow for floating-point summation.
                pruned = via > incumbent + 1e-12*max(1.,incumbent)
                prices[pruned] = np.inf
                if audit is not None:
                    audit.update(pruned_edges=int(pruned.sum()),incumbent=float(incumbent))
