import unittest
import numpy as np
import pandas as pd
from costfields.horizon_integration import weak_lengths
from experiments.geological_reconstruction import designs
from geology.synthetic_models import load_models
from geology.reconstruction import HorizonGrid,fit_contacts,fit_window,observations,true_heights
from reference.horizon_graph import clip_horizons
from routing.lattice import Lattice


class GeologicalReconstructionTests(unittest.TestCase):
    def test_subedge_disk_and_kink(self):
        xy=(np.array([0.,10.]),np.array([0.,10.]))
        base=np.array([[0.,0.],[0.,8.]])
        fit=HorizonGrid(xy,base,base+2,None)
        a=np.array([[0.,10.,4.]])
        b=np.array([[10.,0.,4.]])
        # On the opposite diagonal the base rises from 0 to 4 then falls to 0.
        expected=np.linalg.norm(b-a)/2
        for fn in (weak_lengths,clip_horizons):
            np.testing.assert_allclose(fn(fit,a,b),expected,atol=1e-10)
            flat=HorizonGrid(xy,0*base,0*base+5,(5,5,2))
            np.testing.assert_allclose(fn(flat,np.array([[0.,5.,3.]]),np.array([[10.,5.,3.]])),[6.])

    def test_circle_uses_observed_intervals(self):
        obs=pd.DataFrame(dict(site=list("abcde"),kind=["interval"]*5,unit=["host","weak","weak","weak","weak"],
                              x=[1,3,-1,1,1],y=[1,1,1,3,-1]))
        disk,absent=fit_window(obs)
        self.assertEqual(absent,1)
        np.testing.assert_allclose(disk,[1,1,1])
        self.assertEqual(fit_window(obs[obs.unit=="weak"]),(None,0))

    def test_noiseless_dipping_horizons(self):
        cfg,prior=designs()
        model=load_models()[1]["S2"]
        data=observations(model,prior,cfg|{"collar_sd_m":0,"contact_sd_m":0,"attitude_sd_deg":0},"balanced",601)
        axes=Lattice(prior["bounds_m"],prior["core_step_m"]).axes[:2]
        base,top,_=fit_contacts(data[data["rank"]<=4],axes,cfg)
        expected=true_heights(model,np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1))
        # The local interpolator can depart from the global plane outside its control points.
        for h,truth in zip((base,top),expected):
            self.assertLess(np.median(abs(h-truth)),3.)
        self.assertTrue((top>base).all())
