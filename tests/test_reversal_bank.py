import unittest
from pathlib import Path

from omega_pilot.reversal_prepare import assess, load_bank


class ReversalBankTests(unittest.TestCase):
    def test_cpu_gate_replay(self):
        path = Path(__file__).resolve().parents[1]/"research"/"reversal-prepare-28638"
        data = load_bank(path)
        checks = assess(data)
        self.assertTrue(checks["eligible"])
        self.assertEqual(checks["total"], 4608)
        self.assertEqual(checks["control_pairs"], 768)
        self.assertLessEqual(checks["matched"]["5"], checks["matched"]["10"])
        data["oracle"][0, 1, 1, 1] = float("nan")
        self.assertFalse(assess(data)["eligible"])
