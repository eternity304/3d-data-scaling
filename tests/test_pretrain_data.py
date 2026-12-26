import unittest

import numpy as np

from omega_pilot.pretrain_data import SPLITS, sequence


class PretrainingDataTests(unittest.TestCase):
    def test_geometry_and_order(self):
        first = sequence(710000)
        for key, value in sequence(710000).items():
            np.testing.assert_array_equal(first[key], value)
        self.assertEqual(first["rgb"].shape, (4, 3, 64, 64))
        self.assertEqual(first["depth"].shape, (4, 8, 8))
        self.assertTrue((first["depth"] > 0).all())
        self.assertEqual(first["order"][0], 0)
        np.testing.assert_array_equal(first["rotation"][0], np.eye(3))
        np.testing.assert_array_equal(first["translation"][0], np.zeros(3))
        np.testing.assert_allclose(np.linalg.det(first["rotation"]), 1., atol=1e-6)

    def test_seed_ranges(self):
        seeds = set()
        for start, count in SPLITS.values():
            block = set(range(start, start+count))
            self.assertFalse(block & seeds)
            seeds |= block
