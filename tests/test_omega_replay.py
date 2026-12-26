import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.omega_plot import plot
from omega_pilot.omega_replay import camera_stats, replay
from omega_pilot.stage1_report import resample


class FrozenReplayTests(unittest.TestCase):
    def test_paired_success_and_undefined_directions(self):
        errors = np.zeros((4, 2, 2, 3, 3))
        errors[:, 0, :, :, :2] = [2, 15]
        errors[:, 1, :, 0, 0] = 2.1
        errors[:, 1, :, 1, 1] = np.nan
        result = camera_stats(errors, True, resample(np.arange(4) % 2))
        self.assertEqual(result["attempts"], 24)
        self.assertEqual(result["passed"], [24, 8])
        self.assertEqual(result["undefined"], [0, 8])
        self.assertEqual(result["failures"]["rotation_only"], [0, 8])
        self.assertEqual(result["failures"]["direction_only"], [0, 8])
        self.assertAlmostEqual(result["success"]["difference"]["low"], 2/3)
        self.assertAlmostEqual(result["rotation_pass"]["swap"]["mean"], 2/3)
        self.assertAlmostEqual(result["direction_pass"]["swap"]["mean"], 2/3)

    def test_zero_baseline_and_identity_check(self):
        errors = np.zeros((4, 2, 1, 3, 3))
        draws = resample(np.arange(4) % 2)
        with self.assertRaisesRegex(ValueError, "zero travel"):
            camera_stats(errors, False, draws)
        errors[..., 1] = np.nan
        self.assertEqual(camera_stats(errors, False, draws)["passed"], [12, 12])
        errors[:, 0, :, :, 2] = 1
        with self.assertRaises(AssertionError):
            camera_stats(errors, False, draws)

    def test_replay_from_per_clip_sums(self):
        folder = Path(__file__).resolve().parents[1]/"research"/"omega-frozen-28569"
        result = replay(folder)
        self.assertEqual(result["camera"]["mixed"]["attempts"], 192)
        self.assertEqual(result["camera"]["pure_rotation"]["attempts"], 48)
        self.assertEqual(sum(r["far_queries"] for r in result["conditions"]), result["counts"][-1])
        for i in (0, 1):
            mixed = result["camera"]["mixed"]
            self.assertEqual(mixed["passed"][i],
                             sum(r["passed"][i] for r in result["conditions"] if r["baseline"]))
            self.assertEqual(mixed["attempts"]-mixed["passed"][i],
                             sum(f[i] for f in mixed["failures"].values()))
        self.assertEqual(result, json.loads((folder/"paired.json").read_text()))
        self.assertEqual(plot(result)+"\n", (folder/"diagnostic.svg").read_text())
