import json
import unittest
from pathlib import Path

from tests.archive_checks import assert_replay
from omega_pilot.reversal_plot import plot
from omega_pilot.reversal_report import report


class ReversalArchiveTests(unittest.TestCase):
    def test_paired_archive(self):
        folder = Path(__file__).resolve().parents[1]/"research"/"reversal-frozen-28641"
        result = report(folder)
        saved = json.loads((folder/"summary.json").read_text())
        assert_replay(self, result, saved)
        self.assertEqual((folder/"reversal.svg").read_text(), plot(saved)+"\n")
        transitions = result["transitions"]
        for i, row in enumerate(transitions["all"]):
            for j, n in enumerate(row):
                self.assertEqual(n, transitions["low"][i][j]+transitions["high"][i][j])
        joint = sum(transitions["all"][-1])
        self.assertEqual(joint, result["models"]["reproduction"]["groups"]["factorial"]["joint"])
        for model in result["models"].values():
            self.assertEqual(model["matched"]["10"]["n"], 495)
            self.assertEqual(model["whole_clip"]["n"], 333)
            groups = model["groups"]
            for field in ("n", "direction_pass", "center_pass", "joint"):
                self.assertEqual(groups["factorial"][field],
                                 groups["opposing"][field]+groups["reinforcing"][field])
                self.assertEqual(groups["factorial"][field],
                                 groups["travel+1"][field]+groups["travel-1"][field])
