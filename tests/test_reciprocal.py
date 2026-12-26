import unittest

import numpy as np

from omega_pilot.reciprocal_analysis import compare, endpoint_gap, ratios


class ReciprocalTests(unittest.TestCase):
    def test_gaps_and_direction(self):
        self.assertEqual(endpoint_gap(np.array([1., 2., 8., 4.])), 2.5)
        values = dict(fixed=dict(gaps=dict(fixed=2., varied=6.)),
                      varied=dict(gaps=dict(fixed=4., varied=1.)))
        self.assertEqual(ratios(values), dict(fixed=3., varied=4.))
        values["fixed"]["gaps"]["fixed"] = 0.
        with self.assertRaises(ValueError):
            ratios(values)

    def test_exposure_policies(self):
        x = np.arange(8.)
        scores = {k: -x for k in ("turn", "visibility", "train", "norm")}
        for k in ("fixed", "varied"):
            scores[k] = scores["self_" + k] = scores[k + "_8"] = -x
            scores["self_" + k + "_8"] = x
        result = compare(scores, dict(fixed=x, varied=x))["main"]
        self.assertEqual(result["weighted_8"]["pair"], 0.)
        self.assertEqual(result["self_weighted_8"]["pair"], 1.)
        self.assertEqual(result["self_weighted"]["pair"], 0.)
