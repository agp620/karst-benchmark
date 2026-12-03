import unittest
from dataclasses import replace
import numpy as np
from costfields.folded_integration import integrate
from experiments.generator_comparison import GraphDistances, corridor
from experiments.routing_efficiency import screened
from geology.synthetic_models import Bed, Fold, load_models
from reference.folded_intersections import lengths
from routing.lattice import Lattice


class GeneratorComparisonTests(unittest.TestCase):
    def test_double_contact_inside_single_folded_edge(self):
        _,models=load_models()
        model=replace(models["S1"],fold=Fold(20.,1000.,90.),beds=(Bed(0.,2.,()),))
        origin=np.asarray(model.anchor)
        a=origin+np.array([[200.,0,20.5],[300.,0,20.5]])
        b=a[::-1].copy()
        self.assertFalse(model.weak(a).any())
        self.assertTrue(model.weak((a+b)/2).all())
        expected=1000*np.arccos(19.5/20)/np.pi
        exact,bound=lengths(model,a,b,1e-10)
        estimated=integrate(model,a,b,{"root_bisections":41},dict(point_queries=0,edge_queries=0))[0]
        np.testing.assert_allclose(estimated,expected,rtol=0,atol=1e-9)
        self.assertTrue((abs(exact-expected)<=bound+1e-10).all())

    def test_pruning_retains_ties_and_expensive_shortcut_competitor(self):
        grid=Lattice.from_axes([np.arange(12),np.arange(3),np.arange(2)],6)
        ends=[0,4,20]
        low=grid.length
        cost=low.copy()
        cost[(grid.a[:,0]==1)&(grid.b[:,0]==2)&(grid.a[:,1]==1)]+=9
        for first in [cost,low]:
            calls=[]
            def price(ids):
                calls.extend(ids)
                return cost[ids]
            selected,ratio,_=screened(grid,ends,low,first,price)
            self.assertEqual(len(calls),len(set(calls)))
            self.assertGreater(ratio,0)
            full=GraphDistances(grid,cost)
            for inlet in ends[:-1]:
                optimum=full.route(inlet,ends[-1])[1]
                self.assertEqual(GraphDistances(grid,selected).route(inlet,ends[-1])[1],optimum)
                src=full.tree(inlet)[0]
                dest=full.tree(ends[-1])[0]
                via=cost+np.minimum(src[grid.left]+dest[grid.right],src[grid.right]+dest[grid.left])
                self.assertTrue(np.isfinite(selected[via==optimum]).all())

    def test_corridor_contains_equal_cost_alternatives(self):
        grid=Lattice.from_axes([np.arange(2)]*3,6)
        masks=corridor(GraphDistances(grid,grid.length),[0,7],[0.,.05])
        self.assertTrue(masks[0][0].all())
        np.testing.assert_array_equal(masks[0][0],masks[0][1])
