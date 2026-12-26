import unittest

import numpy as np

from omega_pilot.reversal_report import SHAPE, TRAVEL, paired, summarize_model


class ReversalReportTests(unittest.TestCase):
    def setUp(self):
        self.geom = np.zeros((*SHAPE[:-1], 2, 3, 3))

    def test_direction_follows_motion(self):
        d = np.zeros(SHAPE)
        d[:, :, 1] = 30.
        d[:, :, 2] = np.nan
        s = summarize_model(dict(rotation=np.zeros(SHAPE), direction=d, center=d), self.geom)
        self.assertTrue(s["reversal"])
        self.assertEqual(s["gap"]["direction"]["low"], 1.)
        self.assertEqual(s["groups"]["factorial"]["n"], 1536)
        self.assertEqual(s["groups"]["travel-1_turn+1"]["direction_pass"], 384)
        self.assertEqual(s["groups"]["travel+1_turn+1"]["direction_pass"], 0)
        self.assertEqual(s["groups"]["depth_control"]["undefined"], 768)
        self.assertEqual(s["matched"]["10"]["direction"]["mean"], 0.)

    def test_fixed_turn_effect_does_not_pass(self):
        d = np.zeros(SHAPE)
        d[:, TRAVEL < 0, 0] = 60
        d[:, TRAVEL > 0, 1] = 60
        s = summarize_model(dict(rotation=np.zeros(SHAPE), direction=d, center=d), self.geom)
        self.assertFalse(s["reversal"])
        self.assertEqual(s["gap"]["direction"]["mean"], 0.)
        self.assertEqual(s["by_travel"]["-1"]["direction"]["mean"], -1.)

    def test_mask_weights_layouts_equally(self):
        x = np.zeros((SHAPE[0], 3, 3))
        mask = np.zeros_like(x, dtype=bool)
        self.assertIsNone(paired(x, mask))
        mask[0] = True
        x[0] = 1
        self.assertEqual(paired(x, mask)["mean"], 1.)
        mask[1, 0, 0] = True
        self.assertEqual(paired(x, mask)["mean"], .5)
