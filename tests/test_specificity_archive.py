"""Check the paired panel from indexed removals and direct recipient averages."""

import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.specificity import METHODS, audit, contrasts
from omega_pilot.specificity_analysis import holm, permutation_stats, read

RESEARCH = Path(__file__).resolve().parents[1] / "research"
ROOT = RESEARCH / "specificity-28405"


class SpecificityArchiveTests(unittest.TestCase):
    def test_outcomes_and_gains(self):
        _, panels = read(ROOT)
        report = json.loads((ROOT / "summary.json").read_text())
        self.assertEqual(set(report), set(METHODS))
        for m, changes in panels.items():
            self.assertEqual(changes.shape, (16, 64, 64))
            matrix = changes.mean(0)
            truth = matrix.diagonal().mean()
            matched = np.mean([matrix[i, j] for i in range(64) for j in range(64)
                               if i != j and i % 2 == j % 2])
            swap = np.mean([matrix[i, i+1 if i%2 == 0 else i-1] for i in range(64)])
            for name, control in (("scene_gain", matched), ("baseline_gain", swap)):
                self.assertAlmostEqual(truth-control, report[m][name]["estimate"], places=16)
                self.assertGreaterEqual(report[m][name]["adjusted_p"],
                                        report[m][name]["randomization_p"])

    def test_recipient_randomizations(self):
        rng = np.random.default_rng(12)
        raw = rng.normal(size=(5, 8, 8))
        perm = np.array([[3, 0, 2, 1]])
        sign = np.array([[1., 1., -1., -1.]])
        result = permutation_stats(raw, perm, sign)
        scene = raw[:, :, [6, 7, 0, 1, 4, 5, 2, 3]]
        swap = raw[:, :, [0, 1, 2, 3, 5, 4, 7, 6]]
        for key, panel in (("scene_gain", scene), ("baseline_gain", swap)):
            self.assertAlmostEqual(result[key][0], contrasts(panel)[key].mean())
        np.testing.assert_allclose(holm(np.array([.04, .01, .03])), [.06, .03, .06])

    def test_coverage(self):
        stats = audit(RESEARCH)
        stored = json.loads((RESEARCH / "specificity-audit.json").read_text())
        self.assertEqual(stats["coverage"], stored["coverage"])
        for counts in stats["coverage"].values():
            self.assertEqual(counts["same_count_and_scenes"], 0)
