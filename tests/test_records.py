"""Audit archived pilot measurements without torch, credentials or a scheduler."""

import json
import unittest
from pathlib import Path

from omega_pilot.analyze import summarize

RUNS = Path(__file__).resolve().parents[1] / "research" / "runs"


class RecordTests(unittest.TestCase):
    def test_archived_summary(self):
        for path in sorted(RUNS.glob("*/summary.json")):
            with self.subTest(run=path.parent.name):
                report = summarize(path.parent)
                expected = json.loads(path.read_text())
                for target in ("rotation_deg", "depth_absrel"):
                    for split in ("score", "dev"):
                        data = report[target][split]
                        stored = expected[target][split]
                        self.assertEqual(data["agreement"], stored["agreement"])
                        self.assertEqual(data["repeat"], stored["repeat"])
                        self.assertAlmostEqual(data["original"], stored["original"])
                        self.assertAlmostEqual(data["mean_post_equal_pairs"], stored["mean_post_equal_pairs"])
                        for key, value in data["rho"].items():
                            self.assertAlmostEqual(value, stored["rho"][key])

    def test_replicated_inputs(self):
        a, b = RUNS / "28347-adamw", RUNS / "28347-sgd"
        for name in ("manifest.json", "pre.json"):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes())
