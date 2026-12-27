import json
import unittest
from pathlib import Path

from archive_checks import assert_replay
from omega_pilot.detail_plot import plot
from omega_pilot.detail_report import report
from omega_pilot.drone_data import sha


class DetailReplayTests(unittest.TestCase):
    def test_archived_interaction(self):
        root = Path(__file__).resolve().parents[1]/"research"/"detail-29775"
        self.assertEqual(sha(root/"panel.json"),
                         "a6286e941f23e2a616a983259fa0a5a4ccb4758cca6946822f8e56dfed55d2a8")
        self.assertEqual(sha(root/"frozen.npz"),
                         "fc0fe25cb5538e6c50516a37b824a2557fcfe644afb82a6f6de1960193349be8")
        saved = json.loads((root/"report.json").read_text())
        actual = report(root)
        assert_replay(self, actual, saved)
        self.assertEqual(plot(saved), (root/"reference.svg").read_text())
        for metric, key in (("point", "paired"), ("true_focal", "true_focal_paired")):
            by_input = actual["groups"]
            for c, cell in actual["effects"][metric]["native_gain_minus_degraded"].items():
                self.assertAlmostEqual(cell["mean"], by_input["native"][key][c]["gain"]
                                       - by_input["antialiased64"][key][c]["gain"])
