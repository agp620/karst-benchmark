import json
import unittest

import numpy as np

from experiments.uncertainty_propagation import DESIGN
from geology.synthetic_models import load_models
from geology.perturbations import change, interface_distance, tent_integral, tent_reference, weak_lengths, weak_nodes
from metrics.spatial_distances import Supports, distances
from routing.lattice import Lattice


class UncertaintyPropagationTests(unittest.TestCase):
    def test_closed_parallel_face(self):
        m = change(load_models()[1]["S2"], "P3", [15, 30], {})
        a = np.array([[1450., 1000., 300.]])
        b = np.array([[1450., 1050., 325.]])
        class Edge:
            pass
        edge = Edge()
        for edge.a, edge.b in [(a,b),(b,a)]:
            self.assertTrue(weak_nodes(m, edge.a).all())
            for length in weak_lengths(m, edge):
                np.testing.assert_allclose(length, np.linalg.norm(a-b), atol=1e-10)

    def test_window_and_fault_interface_distances(self):
        models = load_models()[1]
        pts = np.array([[1500.,1000.,300.],[1700.,1000.,350.],[1800.,1000.,350.]])
        np.testing.assert_allclose(interface_distance(models["S3"],pts), [250.,np.hypot(50,25),25.])
        fault_pts = np.array([[1505.,1000.,300.],[1300.,1000.,340.],[1800.,1000.,410.]])
        np.testing.assert_allclose(interface_distance(models["S4"],fault_pts),[5*np.sin(np.pi/3),15,10])

    def test_pyramid_crossing(self):
        design = json.loads(DESIGN.read_text())
        m = change(load_models()[1]["S1"],"P4",65,design)
        a = np.array([[1300.,1025.,300.],[1550.,1025.,275.]])
        b = np.array([[1800.,1025.,300.],[1550.,1025.,425.]])
        for audit in (tent_reference, tent_integral):
            for p,q in [(a,b),(b,a)]:
                np.testing.assert_allclose(audit(m,p,q), [500*12.5/65,25],atol=1e-9)

    def test_common_physical_support(self):
        bounds = [[0,20],[0,10],[0,10]]
        networks = []
        for step in (5,10):
            grid = Lattice(bounds,[step]*3)
            ids = np.where((grid.xyz[:,1]==0)&(grid.xyz[:,2]==0))[0]
            support = Supports(grid,bounds,3,[1,1,1],1)
            path = support.describe([ids,ids[-2:]])
            self.assertAlmostEqual(path["length"],20)
            self.assertAlmostEqual(path["shared"],step/20)
            networks.append(path)
        _,buffer,p90 = distances(*networks)
        self.assertEqual(buffer,0.)
        self.assertAlmostEqual(p90,0.)
