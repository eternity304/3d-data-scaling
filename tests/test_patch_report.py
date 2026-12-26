import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from omega_pilot.patch_plot import plot
from omega_pilot.patch_report import CHANCE, ordering, report, screen
from omega_pilot.stage1_report import SHAPE, resample


class RetrievalSummaryTests(unittest.TestCase):
    def test_flow_sign_and_ties(self):
        shape = SHAPE
        plus = np.broadcast_to(np.array([-1., 1.]).reshape(1, 1, 1, 2, 1, 1), shape)
        np.testing.assert_array_equal(ordering(plus), np.tile([1., .5], (32, 1)))
        np.testing.assert_array_equal(ordering(-plus), np.tile([0., .5], (32, 1)))

    def test_all_margins_are_required(self):
        draws = resample(np.arange(32) % 2, 100)
        base = np.ones(32)*CHANCE
        good = base+.02
        self.assertTrue(screen(good, base, base, draws)["passed"])
        for a, b, c in ((base, base/2, base/2), (good, good, base), (good, base, good)):
            self.assertFalse(screen(a, b, c, draws)["passed"])

    def test_centered_and_head_replay(self):
        folder = Path(__file__).resolve().parents[1]/"research/retrieval-detail-28498"
        expected = json.loads((folder/"summary.json").read_text())
        replay = report(folder)
        self.assertEqual(len(replay), 22)
        for key, rows in replay.items():
            for seed, values in rows.items():
                for metric, summary in values.items():
                    self.assertAlmostEqual(summary["mean"], expected[key][seed][metric]["mean"])

    def test_frozen_replay(self):
        folder = Path(__file__).resolve().parents[1]/"research/retrieval-28493"
        expected = json.loads((folder/"summary.json").read_text())
        actual = report(folder)
        ElementTree.fromstring(plot(expected))
        self.assertEqual(plot(expected), (folder/"layers.svg").read_text().strip())
        self.assertEqual(actual["passed"], expected["passed"])
        self.assertEqual(actual["counts"], expected["counts"])
        self.assertEqual(actual["identity"]["far"], 0)
        for size, group in actual["models"].items():
            for name, layer in group["layers"].items():
                ref = expected["models"][size]["layers"][name]
                self.assertAlmostEqual(layer["far"]["mean"], ref["far"]["mean"])
                self.assertAlmostEqual(layer["texture_gap"]["mean"], ref["texture_gap"]["mean"])
