import hashlib
import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.stage1_pixels import estimate, unique_pixels
from omega_pilot.stage1_report import SHAPE, direction, resample, summarize


class CorrespondenceTests(unittest.TestCase):
    def test_archived_signs_and_ordering(self):
        root = Path(__file__).resolve().parents[1]/"research"
        source = root/"stage1-28470/measurements.npz"
        control = root/"stage1-pixels-28476"
        saved = json.loads((control/"pixels.json").read_text())
        self.assertEqual(saved["source"], hashlib.sha256(source.read_bytes()).hexdigest())
        with np.load(source) as data, np.load(control/"pixel-paths.npz") as pixels:
            truth = data["truth"].reshape(*SHAPE, 2)
            indices = resample(data["axis"].reshape(32, -1)[:, 0])
            self.assertEqual(saved["unsupported"], int((pixels["counts"] == 0).sum()))
            for name, i, j in (("flow_travel", 0, 0), ("flow_turn", 0, 1),
                               ("travel", 1, 0), ("turn", 2, 1)):
                stats = direction(pixels["paths"][..., i], truth[..., j], 3+j)
                for k in ("order", "sign"):
                    self.assertEqual(saved[name][k], summarize(stats[k], indices))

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
