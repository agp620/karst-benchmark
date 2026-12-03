"""Unique undirected edges, multiplicity and topology of a single-outlet network."""
import numpy as np


def network_geometry(paths, shape, spacing):
    keys = []
    size = np.prod(shape)
    for line in paths:
        nodes = np.ravel_multi_index(np.asarray(line).T, shape)
        a, b = nodes[:-1], nodes[1:]
        keys.append(np.minimum(a,b)*size + np.maximum(a,b))
    ids, count = np.unique(np.concatenate(keys), return_counts=True)
    a, b = np.divmod(ids, size)
    start = np.column_stack(np.unravel_index(a, shape))*spacing
    end = np.column_stack(np.unravel_index(b, shape))*spacing
    lengths = np.linalg.norm(end-start, axis=1)
    nodes, degree = np.unique(np.r_[a,b], return_counts=True)
    metrics = dict(length_m=lengths.sum(), branches=int((degree>=3).sum()),
                   loops=len(ids)-len(nodes)+1, shared=lengths[count>1].sum()/lengths.sum())
    return a, b, start, end, lengths, metrics
