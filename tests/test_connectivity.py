import json
import unittest
import numpy as np
from experiments.connectivity import (DESIGN,axes_for,design,geology,geometry_price,
                                grids,p90,terminals)
from geology.synthetic_models import load_models


class ConnectivityTests(unittest.TestCase):
    def test_graph_and_phase(self):
        cfg=json.loads(DESIGN.read_text())
        self.assertEqual(len(list(design(cfg))),292)
        fixed=tuple(map(tuple,cfg["bounds_m"]))
        for phase in (0,.25,.5):
            axes=axes_for(fixed,[100,100,50],phase)
            for axis,(lo,hi) in zip(axes,fixed):
                self.assertEqual((axis[0],axis[-1]),(lo,hi))
            for k in (6,18,26):
                grid,ref,order=grids(fixed,(100,100,50),phase,k)
                np.testing.assert_array_equal(grid.length,ref.length[order])
                src,dst=terminals(grid,False)
                np.testing.assert_array_equal(grid.xyz[[src,dst]],np.array(fixed).T)
    def test_hidden_slab(self):
        cfg=json.loads(DESIGN.read_text())
        geo,models=load_models()
        m,spec=geology(cfg["cases"][0],cfg,models,geo["models"])
        grid,ref,order=grids(tuple(map(tuple,cfg["bounds_m"])),(100,100,50),.25,26)
        r0,_,_=geometry_price("R0d",m,spec,grid,ref,cfg)
        truth,_,_=geometry_price("Rref",m,spec,grid,ref,cfg)
        weak,_,_=geometry_price("R4",m,spec,grid,ref,cfg)
        self.assertTrue(((r0==0)&(truth[order]>0)).any())
        np.testing.assert_allclose(weak,truth[order],atol=1e-9)
    def test_distance_to_segment(self):
        a=np.array([[0.,0,0],[10,0,0]])
        b=np.array([[0.,3,0],[5,3,0],[10,3,0]])
        self.assertAlmostEqual(p90(a,b,1),3)
        self.assertAlmostEqual(p90(a,np.vstack([a[0],a.mean(axis=0),a[1]]),1),0)
