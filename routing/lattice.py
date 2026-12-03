"""Full undirected 26-neighbour Cartesian graph with stable node and edge order."""
from itertools import product
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class Lattice:
    def __init__(self, bounds, spacing):
        self.axes = []
        for (lower, upper), step in zip(bounds, spacing, strict=True):
            if step <= 0 or upper <= lower:
                raise ValueError("Increasing bounds and positive steps required")
            intervals = (upper - lower) / step
            if not np.isclose(intervals, round(intervals)):
                raise ValueError("Bounds must span whole grid intervals")
            self.axes.append(lower + np.arange(round(intervals)+1)*step)
        self._build(26)

    @classmethod
    def from_axes(cls, axes, neighbors):
        grid = cls.__new__(cls)
        grid.axes = [np.asarray(axis,dtype=float) for axis in axes]
        if len(grid.axes)!=3 or any(len(axis)<2 or not (np.diff(axis)>0).all() for axis in grid.axes):
            raise ValueError("Expected three strictly increasing axes")
        grid._build(neighbors)
        return grid

    def _build(self, neighbors):
        max_axes = {6:1,18:2,26:3}[neighbors]
        self.shape = tuple(map(len, self.axes))
        ij = np.indices(self.shape).reshape(3, -1).T
        self.xyz = np.column_stack([axis[col] for axis, col in zip(self.axes, ij.T)])
        blocks = []
        for delta in product((-1, 0, 1), repeat=3):
            if delta <= (0, 0, 0) or np.count_nonzero(delta)>max_axes:
                continue
            other = ij + delta
            first = np.flatnonzero(((other >= 0) & (other < self.shape)).all(axis=1))
            blocks.append(np.column_stack([first, np.ravel_multi_index(other[first].T, self.shape)]))
        self.left, self.right = np.vstack(blocks).T
        self.a, self.b = self.xyz[self.left], self.xyz[self.right]
        self.length = np.linalg.norm(self.b-self.a, axis=1)
        self.keys = self.left*len(ij) + self.right
        self.order = np.argsort(self.keys)

    def route(self, weights, inlet, outlet):
        keep = np.isfinite(weights)
        if np.isnan(weights).any() or (weights <= 0).any():
            raise ValueError("Weights must be positive or +infinity")
        left, right, price = self.left[keep], self.right[keep], weights[keep]
        graph = csr_matrix((np.tile(price, 2), (np.r_[left, right], np.r_[right, left])),
                           shape=(len(self.xyz),)*2)
        dist, pred = dijkstra(graph, indices=outlet, return_predecessors=True)
        if not np.isfinite(dist[inlet]):
            return None, None
        nodes = [inlet]
        while nodes[-1] != outlet:
            nodes.append(int(pred[nodes[-1]]))
        return np.asarray(nodes), float(dist[inlet])

    def edge_ids(self, nodes):
        left, right = nodes[:-1], nodes[1:]
        keys = np.minimum(left, right)*len(self.xyz) + np.maximum(left, right)
        ids = self.order[np.searchsorted(self.keys[self.order], keys)]
        np.testing.assert_array_equal(self.keys[ids], keys)
        return ids
