import json
from pathlib import Path
import unittest
import numpy as np
from analysis.quartet import contrasts
from analysis.variance import components
from experiments.run import quartet
from routing.lattice import Lattice
from routing.lazy import shortest_path


class Methods(unittest.TestCase):
    def test_lazy_solver(self):
        grid = Lattice([(0,1)]*3, [1]*3)
        weights = grid.length.copy()
        source, outlet = 0, 7
        direct = grid.edge_ids(np.array([source,outlet]))
        weights[direct] = np.inf
        route, cost, evaluated = shortest_path(grid, grid.length, lambda ids: weights[ids], source, outlet)
        self.assertGreater(len(route), 2)
        self.assertIn(direct[0], evaluated)
        self.assertEqual(cost, grid.route(weights, source, outlet)[1])
        _, cost, _ = shortest_path(grid, grid.length, lambda ids: np.full(len(ids),np.inf), source, outlet)
        self.assertIsNone(cost)
        with self.assertRaises(ValueError):
            shortest_path(grid, grid.length, lambda ids: grid.length[ids]*.5,source,outlet)

    def test_quartet_exchange(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/quartet.json").read_text())
        rows = quartet(cfg).set_index("configuration")
        self.assertEqual(rows.loc["C00","inlet_node"],rows.loc["C10","inlet_node"])
        self.assertEqual(rows.loc["C01","outlet_node"],rows.loc["C11","outlet_node"])
        self.assertNotEqual(rows.loc["C00","inlet_node"],rows.loc["C01","inlet_node"])
        self.assertEqual(rows.loc["C00","field_phase_m"],rows.loc["C01","field_phase_m"])
        self.assertEqual(rows.loc["C10","field_phase_m"],rows.loc["C11","field_phase_m"])
        other = quartet(cfg | {"field_seed":cfg["field_seed"]+1})
        self.assertFalse(np.allclose(rows.path_cost, other.path_cost))
        lazy = quartet(cfg | {"search":"lazy"})
        np.testing.assert_allclose(rows.path_cost, lazy.path_cost, rtol=1e-13)
        effects = contrasts(rows.path_cost)
        self.assertAlmostEqual(effects["field"]+effects["mapping"]+effects["interaction"], effects["joint"])

    def test_factorial(self):
        x = np.array([-1.,1.])
        response = x[:,None] + 2*x[None,:] + 3*x[:,None]*x[None,:]
        self.assertEqual(components(response, ["field","mapping"]),
                         {("field",):1.,("mapping",):4.,("field","mapping"):9.})
