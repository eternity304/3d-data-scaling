import unittest

import numpy as np
import torch

from omega_pilot.reference_points import losses, pack, points, rays, sample_depth
from omega_pilot.pretrain_model import Geometry
from omega_pilot.reference_prepare import native
from omega_pilot.support_panel import LAYOUTS, WIDTH


class AnchorTests(unittest.TestCase):
    def test_ray_grid_and_interpolation(self):
        for side in (64, 416):
            x = ((torch.arange(side, dtype=torch.float64)+.5)/side).expand(2, side, side)
            np.testing.assert_allclose(sample_depth(x).numpy()[0], rays()[:, 0]+.5, atol=1e-10)
        z = torch.linspace(.5, 1.2, 64).reshape(1, 1, 8, 8)
        g = Geometry(torch.eye(3)[None, None], torch.zeros(1, 1, 3), z, torch.ones(1))
        np.testing.assert_allclose(points(z.numpy().reshape(1, 64), np.ones(2)),
                                   g.points()[:, 0].numpy(), atol=1e-7)

    def test_one_scale_no_calibration_fit(self):
        z = np.linspace(.4, 1.5, 64)[None]
        pred = pack(z*3, np.ones((1, 2)))
        result = losses(pred, z)
        self.assertAlmostEqual(result["scale"][0], 1/3)
        self.assertLess(result["point"][0], 1e-12)
        pred[0, -2] = 1.8
        self.assertGreater(losses(pred, z)["point"][0], .01)
        self.assertLess(losses(pred, z)["true_focal"][0], 1e-12)
        pred[0, 0] = -1
        with self.assertRaises(ValueError):
            losses(pred, z)

    def test_anchor_invariance(self):
        rows = native(LAYOUTS[0])
        self.assertEqual(len(rows), WIDTH)
        for v in rows:
            np.testing.assert_array_equal(rows[0].rgb[0], v.rgb[0])
            np.testing.assert_array_equal(rows[0].depth[0], v.depth[0])
