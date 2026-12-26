import unittest

import numpy as np

from omega_pilot.specificity import METHODS, contrasts, design, selections


class SpecificityTests(unittest.TestCase):
    def test_paired_panel_and_sealed_order(self):
        plan = design()
        self.assertEqual(len(plan["queries"]), 64)
        self.assertFalse(set(plan["scoring"]) & set(plan["evaluation"]))
        top, unique = selections(dict.fromkeys(METHODS, np.ones((256, 64))))
        np.testing.assert_array_equal(unique, [[0, 1, 2]])
        self.assertTrue(all(len(x) == 64 for x in top.values()))

    def test_additive_effects_cancel(self):
        i = np.arange(8)
        values = (i[:, None]**2 + i[None, :])[None].astype(float)
        for key in ("scene_gain", "baseline_gain"):
            self.assertAlmostEqual(contrasts(values)[key].mean(), 0.)
        with self.assertRaises(ValueError):
            contrasts(values[:, :-1, :-1])

    def test_distinct_mechanisms(self):
        i = np.arange(8)
        scene = (i[:, None]//2 == i//2).astype(float)
        path = (i[:, None]%2 == i%2).astype(float)
        gaps = contrasts((scene + 3*path)[None])
        np.testing.assert_allclose(gaps["scene_gain"], 1.)
        np.testing.assert_allclose(gaps["baseline_gain"], 3.)
