import unittest

import numpy as np

from omega_pilot.stage1_pixels import estimate, unique_pixels


class CorrespondenceTests(unittest.TestCase):
    def test_unique_color_only(self):
        image = np.zeros((3, 3, 3), dtype=np.uint8)
        image[:, 1, 2] = [0, 1, 2]
        values, xy = unique_pixels(image)
        np.testing.assert_array_equal(values, [258])
        np.testing.assert_array_equal(xy, [[1, 0]])

    def test_signs_and_rotation_correction(self):
        rng = np.random.default_rng(180)
        u, v = rng.uniform(-18, 18, (2, 250))
        f = 64
        for d in (-3., 3.):
            for a in (-.12, .12):
                c, s = np.cos(a), np.sin(a)
                z = s*(u-d)/f+c
                p, q = (c*(u-d)-s*f)/z, v/z
                _, displacement, angle, n = estimate(
                    np.stack([u, v], -1), np.stack([p, q], -1), f)
                self.assertAlmostEqual(displacement, d)
                self.assertAlmostEqual(angle, a)
                self.assertEqual(n, 250)

    def test_unmatched_is_a_tie(self):
        blank = np.empty((0, 2))
        self.assertEqual(estimate(blank, blank, 64), (0., 0., 0., 0))
