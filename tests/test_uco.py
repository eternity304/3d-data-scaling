import unittest

import numpy as np

from omega_pilot.flow import alignment, describe, sample
from omega_pilot.uco_audit import camera_tables
from omega_pilot.uco_source import scene_key, selected


class UcoTests(unittest.TestCase):
    def test_members(self):
        key = "1-23-456_rgb_video_"+"0"*32
        self.assertEqual(scene_key("1-23-456-"+"0"*32+".tar"), key)
        with self.assertRaises(ValueError):
            scene_key("../"+key)
        rows = [dict(size=i, listed=i > 1, key=str(i)) for i in reversed(range(7))]
        self.assertEqual([r["size"] for r in selected(rows)], [2, 3, 4, 5])

    def test_camera_integrity(self):
        names = [f"{2*i}.png" for i in range(40)]
        k = np.tile(np.eye(3), (40, 1, 1))
        pose = np.tile(np.eye(3, 4), (40, 1, 1))
        camera_tables(names, k, pose)
        with self.assertRaises(ValueError):
            camera_tables(names, k, pose[:-1])
        pose[0, 0, 0] = -1
        with self.assertRaises(AssertionError):
            camera_tables(names, k, pose)

    def test_frontoparallel_translation(self):
        k = np.array([[100., 0, 64], [0, 100, 64], [0, 0, 1]])
        z = np.full((128, 128), 5.)
        rgb = np.tile(np.arange(128)[None, :, None], (128, 1, 3))
        a = np.eye(3, 4)
        anchor = sample(rgb, z, k, a)
        b = a.copy()
        b[0, 3] = -.8
        color = np.roll(rgb, -16, axis=1)
        row = describe(anchor, color, z, k, b)
        self.assertEqual(row["matches"], 56)
        self.assertAlmostEqual(row["displacement"], .16)
        self.assertGreater(row["translation_strength"], 0)
        self.assertIsNone(row["rho"])
        self.assertEqual(row["rgb_mae"], 0)
        self.assertGreater(row["unwarped_mae"], 0)
        self.assertFalse(describe(anchor, color, z*2, k, b)["usable"])
        # A common rescaling must preserve all projected geometry.
        b[0, 3] *= 2
        alt = describe(sample(rgb, 2*z, k, a), color, 2*z, k, b)
        for key in ("parallax_deg", "visibility", "translation_strength"):
            self.assertAlmostEqual(row[key], alt[key])

    def test_signed_alignment(self):
        v = np.array([[1., 2.], [2., 4.]])
        self.assertAlmostEqual(alignment(v, -2*v), -1)
        self.assertAlmostEqual(alignment(v, v), 1)
        self.assertIsNone(alignment(v, 0*v))
