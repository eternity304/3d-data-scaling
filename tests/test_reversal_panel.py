import unittest

import numpy as np

from omega_pilot.reversal_panel import DESIGN, comparable, geometry, views


class ReversalTests(unittest.TestCase):
    def test_independent_world_motion(self):
        self.assertEqual(DESIGN.shape, (768, 6))
        for seed in (11, 12):
            a, b, c = [views(seed, .16, .035, 1.2, x, y, 64) for x, y in ((1, 1), (-1, 1), (1, -1))]
            np.testing.assert_array_equal(a.poses[..., :3], b.poses[..., :3])
            np.testing.assert_array_equal(a.poses[..., 3], -b.poses[..., 3])
            np.testing.assert_allclose(a.poses[..., :3], c.poses[..., :3].swapaxes(-1, -2))
            np.testing.assert_array_equal(a.rgb[0], b.rgb[0])
            np.testing.assert_array_equal(a.rgb[0], c.rgb[0])

    def test_metric_scale_and_anchor(self):
        scene = views(2, .16, .035, .85, -1, 1, 64)
        near = views(2, .16, .035, .85, -1, 1, 64, .5)
        np.testing.assert_array_equal(scene.rgb[0], near.rgb[0])
        np.testing.assert_allclose(scene.poses, near.poses)
        np.testing.assert_allclose(scene.depth[0], 2*near.depth[0])
        self.assertGreater(geometry(near, 4)[:, 2].mean(), geometry(scene, 4)[:, 2].mean())

    def test_controls_require_both_resolutions(self):
        x = np.zeros((2, 3, 2, 3, 3))
        x[0, 1, 1, 0, 0] = .105
        x[0, 2, 0, 2, 1] = 11
        np.testing.assert_array_equal(comparable(x), [[False, True, False], [True]*3])
