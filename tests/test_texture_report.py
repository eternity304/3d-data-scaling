import json
import unittest
from pathlib import Path

import numpy as np

from archive_checks import assert_replay
from omega_pilot.texture_plot import plot
from omega_pilot.texture_data import BANKS, SEEDS, render_block
from omega_pilot.texture_report import compare, panel, report


class TextureReportTests(unittest.TestCase):
    def test_strict_control_gate(self):
        fixed = dict(pairs=768, joint=8)
        diverse = dict(pairs=768, joint=12, angle=2., stationary=7., shuffled=9.,
                       turn_gain=1., travel_gain=1.)
        pairs = [(fixed, diverse)]*len(SEEDS)
        self.assertTrue(compare(pairs)["passed"])
        with self.assertRaises(ValueError):
            compare(pairs[:-1])
        for change in (dict(joint=8), dict(angle=7.), dict(shuffled=2.),
                       dict(turn_gain=0.), dict(travel_gain=-.1)):
            pairs[0] = fixed, dict(diverse, **change)
            self.assertFalse(compare(pairs)["passed"])

    def test_identity_and_stationary_controls(self):
        bank = render_block(BANKS["fresh"][0])
        labels = {"fresh_"+k: v for k, v in bank.items()}
        exact = np.concatenate((bank["rotation"], bank["translation"][..., None]), -1)
        stationary = np.broadcast_to(exact[:, :1], exact.shape)
        for poses, count, gain in ((exact, 48, 1.), (stationary, 0, 0.)):
            row = panel(dict(fresh=poses, fresh_shuffled=exact[:, [0, 2, 3, 1]]), labels, "fresh")
            self.assertEqual(row["joint"], count)
            self.assertAlmostEqual(row["turn_gain"], gain)
            self.assertAlmostEqual(row["travel_gain"], gain)
            self.assertGreater(row["shuffled"], row["stationary"])
            self.assertAlmostEqual(row["sign_advantage"], gain*row["stationary"], places=5)
            self.assertAlmostEqual(row["sign_average"]-row["sign_advantage"], row["angle"])

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]/"research"/"texture-1656703"
        saved = json.loads((root/"report.json").read_text())
        assert_replay(self, report(root), saved)
        self.assertEqual(plot(saved), (root/'texture.svg').read_text())
