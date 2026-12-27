import unittest

import numpy as np

from omega_pilot.detail_report import contrast
from omega_pilot.support_panel import CONTROLS


class ContrastTests(unittest.TestCase):
    def setUp(self):
        self.draws = np.array([[0, 0], [0, 1], [1, 1]])
        self.error = np.ones((2, len(CONTROLS), 2))
        self.plane = np.ones(2)

    def test_components_and_paired_resampling(self):
        self.error[0, 0] = [.5, .75]
        self.error[1, 0] = [.75, .875]
        self.error[1, 1] = [1.125, 1.]
        result = contrast(self.error, self.plane, self.draws)
        primary = result["native_gain_minus_degraded"]["repeat"]
        self.assertEqual(primary["ci"], [.125, .125])
        self.assertEqual(primary["positive"], 2)
        self.assertEqual(result["degraded_minus_native"]["intact"]["mean"], .1875)
        self.assertEqual(result["plane_minus_intact"]["native"]["mean"], .375)

    def test_gain_can_grow_without_intact_improvement(self):
        self.error[0, 1] += .5
        result = contrast(self.error, self.plane, self.draws)
        self.assertEqual(result["native_gain_minus_degraded"]["repeat"]["mean"], .5)
        self.assertEqual(result["degraded_minus_native"]["intact"]["mean"], 0.)
        self.assertEqual(result["degraded_minus_native"]["repeat"]["mean"], -.5)
