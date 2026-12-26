import importlib.util
import unittest

import numpy as np

from omega_pilot.factor_panel import CONDITIONS, DESIGN, SEEDS, clip, signed_gain
from omega_pilot.factor_prepare import measure
from omega_pilot.scene import CameraPath, pose, render


class FactorPanelTests(unittest.TestCase):
    def test_complete_design(self):
        self.assertEqual(DESIGN.shape, (384, 5))
        for seed in SEEDS:
            np.testing.assert_array_equal(DESIGN[DESIGN[:, 0] == seed, 1:], CONDITIONS)

    def test_lens_preserves_layout_and_sampling(self):
        for bad in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                render(1, 0, 32, focal_ratio=bad)
        scene = render(8, .16, 48)
        other = render(8, .16, 48, focal_ratio=scene.focal/48)
        np.testing.assert_array_equal(scene.rgb, other.rgb)
        a, swap = clip(8, .16, .035, -1, .85, size=48)
        b, _ = clip(8, .16, .035, -1, 1.2, size=48)
        np.testing.assert_array_equal(a.poses, b.poses)
        self.assertFalse(np.array_equal(a.rgb, b.rgb))
        self.assertFalse(np.array_equal(a.rgb[1:], swap))

    def test_signed_gain_axes_and_steps(self):
        for axis in ((1, 0), (0, 1)):
            ref = CameraPath(axis, turn=-.145).cameras(.16, 4.)[0]
            for factor in (-1, 0, .5, 1, 1.5):
                out = CameraPath(axis, turn=-.145*factor).cameras(.16, 4.)[0]
                for a, b in zip(out[1:], ref[1:], strict=True):
                    self.assertAlmostEqual(signed_gain(a[:, :3], b[:, :3]), factor)
        with self.assertRaises(ValueError):
            signed_gain(pose(0, 0)[:, :3], np.eye(3))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "requires OpenCV")
    def test_oracle_fixture(self):
        scene = render(17, .72, 128, path=CameraPath(turn=.145))
        geometry, scores, z = measure(scene, 1, 1)
        self.assertEqual(geometry[0], np.count_nonzero(z))
        self.assertGreater(geometry[2], 0)
        np.testing.assert_allclose(scores[0], [0, 0, 1], atol=1e-5)
