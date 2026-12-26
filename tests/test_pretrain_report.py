import json
import unittest
from pathlib import Path

from omega_pilot.pretrain_report import summarize


class ReportTests(unittest.TestCase):
    def test_paired_screens(self):
        result = json.loads((Path(__file__).resolve().parents[1] /
                             "research/pretrain-28447.json").read_text())
        summary = summarize(result)
        self.assertEqual(len(summary["paired_reduction"]), 2)
        result["arms"][1]["checks"][-1]["score"]["point"] = 1e6
        self.assertFalse(summarize(result)["point_pass"])
        with self.assertRaises(ValueError):
            summarize({"arms": result["arms"][:-1]})
