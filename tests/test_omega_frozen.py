import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from omega_pilot.omega_frozen import summarize_runs, verified_cache
from omega_pilot.omega_prepare import CONDITIONS, SCENES


class FrozenReportTests(unittest.TestCase):
    def test_broken_manifest(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"design.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "archived design"):
                verified_cache(Path(tmp))

    def test_paired_layout_and_motion_masks(self):
        folder = Path(__file__).resolve().parents[1]/"research"/"omega-prepare-28531"
        with np.load(folder/"controls.npz") as data:
            counts, rgb = data["counts"], data["rgb"]
        self.assertEqual(counts.sum(0).tolist(), [133312, 100280, 38400])
        size = len(SCENES)*len(CONDITIONS)
        totals = np.zeros((size, 2, 10, 3, 4))
        totals[:, :, 0] = rgb
        totals[:, 0, -1, -1, 0] = counts[:, -1]
        totals[:size//2, 1, -1, -1, 0] = counts[:size//2, -1]
        errors = np.zeros((size, 2, 3, 3))
        errors[:, 1, :, 1] = np.nan
        errors[4::5, 0, :, 0] = 3
        errors[:, 0, :, 1] = 15
        result = summarize_runs(totals, counts, errors)
        json.dumps(result, allow_nan=False)
        self.assertAlmostEqual(result["retrieval"][0][0][-1][0], .431745, places=5)
        self.assertEqual(result["primary_gap"]["mean"], .5)
        poses = result["poses"]
        self.assertEqual(poses["mixed_intact"]["success"]["mean"], 1)
        self.assertEqual(poses["mixed_swap"]["success"]["mean"], 0)
        self.assertEqual(poses["mixed_swap"]["undefined"], 192)
        self.assertEqual(poses["pure_rotation_intact"]["success"]["mean"], 0)
        self.assertEqual(poses["pure_rotation_swap"]["success"]["mean"], 1)
        with self.assertRaisesRegex(ValueError, "empty layout bin"):
            summarize_runs(totals, counts*0, errors)
