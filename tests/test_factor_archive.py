import importlib.util
import json
import unittest
from pathlib import Path

from tests.archive_checks import assert_replay
from omega_pilot.factor_gate import load_bank
from omega_pilot.factor_overlap import support
from omega_pilot.factor_plot import plot
from omega_pilot.factor_report import readouts, report


class FactorArchiveTests(unittest.TestCase):
    def test_sign_overlap(self):
        root = Path(__file__).resolve().parents[1]/"research"/"factor-prepare-28601"
        bank = load_bank(root)
        self.assertEqual(support(bank)["counts"], {"attempts": 384, "5": 20, "10": 53, "20": 136})
        bank["geometry"][:] = 0
        self.assertEqual(support(bank)["counts"]["5"], 384)

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "requires OpenCV")
    def test_predictions_through_paired_summary(self):
        import cv2

        cv2.setNumThreads(1)
        folder = Path(__file__).resolve().parents[1]/"research"/"factor-frozen-28603"
        scores, lenses = readouts(folder)
        self.assertEqual(scores.shape, (16, 24, 2, 3, 8))
        self.assertEqual(lenses.shape, (16, 24, 2, 4, 2))
        result = report(scores, lenses)
        saved = json.loads((folder/"summary.json").read_text())
        for mode in ("intact", "swap"):
            for group, row in result[mode]["groups"].items():
                original = saved[mode]["groups"][group]
                for k, v in row.items():
                    self.assertAlmostEqual(v, original[k], places=6)
            self.assertEqual(sum(x["joint"] for x in result[mode]["cells"]),
                             result[mode]["groups"]["all"]["joint"])
        for name, stats in result["secondary"].items():
            for key, value in stats.items():
                self.assertAlmostEqual(value, saved["secondary"][name][key], places=9)
        assert_replay(self, result, saved)
        self.assertEqual(plot(saved)+"\n", (folder/"contrasts.svg").read_text())
