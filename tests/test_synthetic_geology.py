import unittest
import numpy as np
from geology.synthetic_models import load_models, WINDOW_CARBONATE
from costfields.cost_model import CostField
from experiments.synthetic_geology import verify


class SyntheticGeologyTests(unittest.TestCase):
    def test_frozen_geometry(self):
        report = verify()
        self.assertEqual(report["S5_geometry_sha256"], "8888b3ce767dc8e9c900dcb431297033b142f70ef9998559ade68b90dd0d9967")
        self.assertEqual(report["models"]["S0"]["units_present"],[0])
        self.assertEqual(report["models"]["S5"]["units_present"],[-1,0,1,2,3,4])
        self.assertEqual(report["models"]["S5"]["role"],"held_out")

    def test_contacts_and_windows(self):
        _, models = load_models()
        z = np.array([287.5,300,312.5])
        p = np.stack([z*0+1000,z*0+1000,z],axis=-1)
        np.testing.assert_array_equal(models["S1"].units(p),[1,1,1])
        self.assertEqual(models["S3"].units([1500,1000,300]),WINDOW_CARBONATE)
        self.assertEqual(models["S3"].units([1750,1000,300]),1)
        s5 = models["S5"]
        for x,removed,kept in [(950,1,3),(2000,3,1)]:
            z = np.arange(0,600,.5)
            labels = s5.units(np.column_stack([0*z+x,0*z+1000,z]))
            self.assertIn(WINDOW_CARBONATE,labels)
            self.assertIn(kept,labels)
            self.assertNotIn(removed,labels)
        with self.assertRaises(ValueError):
            s5.units([np.nan,0,0])

    def test_cost_semantics(self):
        cfg, models = load_models()
        p = np.array([[500.,1000,300],[500,1000,100],[1500,1000,300]])
        base = CostField(models["S4"],cfg["cost"])
        np.testing.assert_array_equal(base(p),[6.,1.,1.])
        ends = [[500,1000,300],[2500,1000,300]]
        self.assertAlmostEqual(base(p,"L2",ends)[2]-base(p,"L1")[2],-cfg["cost"]["fault_preference"])
        sealed = CostField(models["S4"],cfg["cost"] | {"weak":np.inf})
        self.assertTrue(np.isinf(sealed(p,"L2",ends)[0]))
        other = CostField(models["S4"],cfg["cost"] | {"seed":77})
        self.assertFalse(np.allclose(other(p,"L1"),base(p,"L1")))
