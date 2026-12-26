import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.direction_analysis import report

ROOT = Path(__file__).resolve().parents[1]/"research"
OUT = ROOT/"direction-28432"
PREV = ROOT/"dose-28430"


class DirectionArchiveTests(unittest.TestCase):
    def test_cross_check_sources(self):
        audit = json.loads((OUT/"audit.json").read_text())
        self.assertEqual(audit["source"], json.loads((PREV/"complete.json").read_text())["hashes"])
        with np.load(OUT/"directions.npz") as controls, np.load(PREV/"curves.npz") as curves:
            np.testing.assert_allclose(controls["initial"], curves["initial"], atol=1e-12)
            norm = curves["norm_0"][:, 0]
            self.assertAlmostEqual(np.median(norm), audit["radius"])
            scale = audit["radius"]/norm
            np.testing.assert_allclose(curves["slope_0"]*scale[..., None],
                                       controls["mini_adam_slope"], atol=1e-9)
            np.testing.assert_array_equal(controls["full_raw_slope"][0] < 0, curves["full_slope"] < 0)

    def test_aggregate_counts_exclude_clip(self):
        stats = report(OUT)
        saved = json.loads((OUT/"summary.json").read_text())
        audit = json.loads((OUT/"audit.json").read_text())
        idx = [audit["policies"].index(f"random_{i:02d}") for i in range(32)]
        with np.load(OUT/"directions.npz") as values:
            for key, row in stats.items():
                for j, fraction in enumerate(audit["fractions"]):
                    current = values[key][:, j][:, idx]
                    lower = current < values["initial"]
                    count = (lower[..., 0] & lower[..., 2:].all(-1)).sum()
                    self.assertEqual(row["random"][str(fraction)]["joint"], int(count))
                    self.assertEqual(saved[key]["random"][str(fraction)]["joint"], int(count))
