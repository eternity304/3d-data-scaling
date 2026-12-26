import json
import unittest
from pathlib import Path

from omega_pilot.factor_gate import assess, load_bank


class FactorGateTests(unittest.TestCase):
    def test_geometry_replay_and_failure_rules(self):
        root = Path(__file__).resolve().parents[1]/"research"/"factor-prepare-28601"
        bank = load_bank(root)
        summary = assess(bank)
        self.assertEqual(summary["pairs"], 1152)
        self.assertEqual(json.loads(json.dumps(summary)), json.loads((root/"summary.json").read_text()))
        self.assertTrue(summary["eligible"])
        bank["errors"][0, 0, 0] = float("nan")
        self.assertFalse(assess(bank)["eligible"])
        bank["errors"][0, 0, 0] = 0
        bank["geometry"][1, 0] = 31
        self.assertFalse(assess(bank)["eligible"])
