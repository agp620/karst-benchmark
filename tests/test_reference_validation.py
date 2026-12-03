import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from costfields.planar_integration import evaluate, prices
from geology.synthetic_models import Fault, load_models
from reference.planar_paths import continuous, exact_edges
from routing.lazy import shortest_path
from routing.lattice import Lattice
from tests.verify_reference_validation import compare_paths, compare_table


class ReplayComparisonTests(unittest.TestCase):
    def test_portable_tolerance_preserves_discrete_fields(self):
        baseline = pd.DataFrame({"edge": [1], "reference_weak_m": [1.0], "integrated_weak_m": [1.0],
                                 "error_m": [0.0]})
        replay = baseline.copy()
        replay.loc[0, "reference_weak_m"] += 1e-12
        compare_table("probes", baseline, replay, portable=True)
        with self.assertRaises(AssertionError):
            compare_table("probes", baseline, replay, portable=False)
        for column, bad_value in (("edge", 2), ("reference_weak_m", 1.0001), ("error_m", np.nan)):
            with self.subTest(column=column), self.assertRaises(AssertionError):
                compare_table("probes", baseline, replay.assign(**{column: bad_value}), portable=True)

    def test_portable_search_workload(self):
        baseline = pd.DataFrame([dict(evaluated=2, edges=4, pruned=1, connected=True,
                                      path_sha256="a", path_cost=3., network_length=2., weak_length=1.,
                                      reference_cost=3., relative_error=0.)])
        replay = baseline.assign(evaluated=3)
        compare_table("graphs", baseline, replay, portable=True)
        with self.assertRaises(AssertionError):
            compare_table("graphs", baseline, replay, portable=False)
        for change in ({"evaluated": 0}, {"evaluated": 5}, {"evaluated": 2.5},
                       {"pruned": 0}, {"connected": False}, {"path_sha256": "b"}):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                compare_table("graphs", baseline, baseline.assign(**change), portable=True)

    def test_portable_paths_preserve_node_sequences(self):
        path = {"case": "case", "grid": "grid", "rule": "R4", "selected": [[0, 0, 0]],
                "reference": [[0, 0, 0]], "continuous": [[0.0, 0.0, 0.0]]}
        with TemporaryDirectory() as tmp:
            original, rerun = Path(tmp) / "original.json", Path(tmp) / "rerun.json"
            original.write_text(json.dumps([path]), encoding="utf8")
            rerun.write_text(json.dumps([path | {"continuous": [[1e-12, 0.0, 0.0]]}]), encoding="utf8")
            compare_paths(original, rerun, portable=True)
            with self.assertRaises(AssertionError):
                compare_paths(original, rerun, portable=False)
            for change in ({"selected": [[1, 0, 0]]}, {"reference": None}, {"continuous": [[0.01, 0.0, 0.0]]}):
                rerun.write_text(json.dumps([path | change]), encoding="utf8")
                with self.subTest(change=change), self.assertRaises(AssertionError):
                    compare_paths(original, rerun, portable=True)


class ReferenceValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg,cls.models = load_models()

    def compare(self,model,spec,start,end,expected):
        a,b = np.array([start],float),np.array([end],float)
        for a,b in [(a,b),(b,a)]:
            exact,permission = exact_edges(spec,model.anchor,a,b)
            value,admit = evaluate(model,a,b)
            np.testing.assert_allclose(exact,[expected],atol=1e-9,rtol=0)
            np.testing.assert_allclose(value,exact,atol=1e-9,rtol=0)
            np.testing.assert_array_equal(admit,permission)
        return value,admit

    def test_hidden_thin_layer_and_horizon(self):
        model=self.models["S1"]
        model=replace(model,beds=(replace(model.beds[0],thickness_m=5),))
        spec=copy.deepcopy(self.cfg["models"]["S1"])
        spec["layers"][0]["thickness_m"]=5
        weak,allow=self.compare(model,spec,[1500,1000,249],[1500,1000,349],5.)
        self.assertTrue(np.isinf(prices(np.array([100.]),weak,allow,1,np.inf,False)[0]))
        self.compare(model,spec,[1500,1000,302.5],[1520,1000,302.5],20.)
        self.compare(model,spec,[1500,1000,350],[1500,1000,302.5],0.)

    def test_cylinder_and_fault_contact(self):
        model=self.models["S3"]
        spec=self.cfg["models"]["S3"]
        self.compare(model,spec,[1200,1000,300],[1800,1000,300],100.)
        self.compare(model,spec,[1200,1250,300],[1800,1250,300],600.)
        model=replace(self.models["S4"],faults=(Fault(1500,90,50),))
        spec=copy.deepcopy(self.cfg["models"]["S4"])
        spec["faults"]=[vars(model.faults[0])]
        v,admit=self.compare(model,spec,[1450,1000,345],[1550,1000,305],0.)
        self.assertFalse(admit[0])
        self.assertTrue(np.isinf(prices(np.array([110.]),v,admit,1,np.inf,True)[0]))

    def test_continuous_transmission(self):
        spec=self.cfg["models"]["S1"]
        anchor=np.array(self.cfg["anchor_m"])
        p,price=continuous(spec,anchor,anchor-[0,0,100],anchor+[0,0,100],1,6)
        self.assertAlmostEqual(price,175+25*6)
        np.testing.assert_allclose(p[1:3,2],[287.5,312.5])
        p,price=continuous(spec,anchor,[1200,900,200],[1600,1000,400],1,6)
        d=np.diff(p,axis=0)
        momentum=np.array([1,6,1])*np.linalg.norm(d[:,:2],axis=1)/np.linalg.norm(d,axis=1)
        np.testing.assert_allclose(momentum,momentum[0],atol=1e-10)
        _,reverse=continuous(spec,anchor,[1600,1000,400],[1200,900,200],1,6)
        self.assertAlmostEqual(price,reverse)

    def test_pruning_preserves_tied_optima(self):
        graph=Lattice([(0,3)]*3,[1]*3)
        true=graph.length.copy()
        audit={}
        result=shortest_path(graph,graph.length,lambda ids:true[ids],0,37,screen=True,audit=audit)
        self.assertEqual(result[1],graph.route(true,0,37)[1])
        self.assertGreater(audit["pruned_edges"],0)
