import unittest
import numpy as np
import pandas as pd
from analysis.geological_bias import METRICS, decomposition
from experiments.geological_bias import classify_reach


class GeologicalBiasTests(unittest.TestCase):
    def test_compensation_and_undefined_regret(self):
        rows=[]
        for group,total in [("compensated",.15),("negative_interaction_only",.22),("invalid",np.nan)]:
            for geology in ("truth","biased"):
                for rule in ("Rref","R0d","R4","R5"):
                    value=(0 if rule=="Rref" else .1) if geology=="truth" else (.2 if rule=="Rref" else total)
                    rows.append(dict(bias="B2",variant="window",endpoint_id=group,field_seed=1,regime="finite",
                                     geology=geology,routing_rule=rule,**dict.fromkeys(METRICS,value)))
        q=decomposition(pd.DataFrame(rows),1e-9).query("routing_rule=='R0d' and metric=='regret'").set_index("endpoint_id")
        self.assertAlmostEqual(q.at["compensated","I_GN"],-.15)
        self.assertTrue(q.at["compensated","compensated"])
        self.assertLess(q.at["negative_interaction_only","I_GN"],0)
        self.assertFalse(q.at["negative_interaction_only","compensated"])
        self.assertFalse(q.at["invalid","all_defined"])
        self.assertTrue(np.isnan(q.at["invalid","I_GN"]))
        self.assertAlmostEqual(q.at["invalid","B_G"],.2)

    def test_reference_denominator(self):
        self.assertEqual(classify_reach(True,False),"false_connection")
        self.assertEqual(classify_reach(False,True),"missed_connection")
        self.assertEqual(classify_reach(True,True),"both_connected")
        self.assertEqual(classify_reach(False,False),"both_disconnected")
