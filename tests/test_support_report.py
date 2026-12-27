import json
import unittest
from pathlib import Path

import numpy as np

from archive_checks import assert_replay
from omega_pilot.drone_data import sha
from omega_pilot.support_plot import plot
from omega_pilot.support_panel import CONTROLS, LAYOUTS, WIDTH
from omega_pilot.support_report import report, summarize


class SupportReportTests(unittest.TestCase):
    def setUp(self):
        self.x = np.ones((2, len(CONTROLS), len(LAYOUTS), WIDTH, 3))
        self.x[:, 0, :, :, 0] = .93
        self.draws = np.random.default_rng(880501).integers(len(LAYOUTS), size=(5000, len(LAYOUTS)))

    def summarize(self):
        return summarize(self.x, [1, 2], self.draws)

    def test_no_selection_across_seeds(self):
        result = self.summarize()
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["paired"]["repeat"]["percent"], 7.)
        self.x[1, 0, :, :, 0] = .96
        result = self.summarize()
        self.assertFalse(result["passed"])
        self.assertEqual(result["per_seed_pass"], [True, False])

    def test_redundant_and_mismatch_controls(self):
        for mode in ("redundant", "mismatch"):
            self.x[:, CONTROLS.index(mode), :, :, 0] = .92
            self.assertFalse(self.summarize()["passed"])
            self.x[:, CONTROLS.index(mode), :, :, 0] = 1.
        self.x[:, CONTROLS.index("second"), :, :, 0] = .92
        self.assertTrue(self.summarize()["passed"])

    def test_layout_uncertainty(self):
        self.x[:, CONTROLS.index("redundant"), :, :, 0] = .92
        self.x[:, CONTROLS.index("redundant"), 0, :, 0] = 1.5
        result = self.summarize()
        self.assertTrue(all(result["per_seed_pass"]))
        self.assertLess(result["paired"]["redundant"]["gain_ci"][0], 0)
        self.assertFalse(result["passed"])

    def test_archive(self):
        research = Path(__file__).resolve().parents[1]/"research"
        root = research/"support-29643"
        self.assertEqual(sha(root/"errors.npz"),
                         "4ff33e7664b200261fc709ebac606c60ac824f4b872d1a946f2f09078bbf1d0c")
        saved = json.loads((root/"report.json").read_text())
        assert_replay(self, report(root, research), saved)
        self.assertEqual(plot(saved), (root/"support.svg").read_text())
