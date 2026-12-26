import json
import unittest
from dataclasses import asdict
from pathlib import Path

from omega_pilot.regimes import STUDIES, configurations
from omega_pilot.regime_analysis import summarize

ROOT = Path(__file__).resolve().parents[1] / "research" / "regimes-28370"


class RegimeArchiveTests(unittest.TestCase):
    def test_shared_anchor_with_different_observations(self):
        for p in STUDIES:
            rows = json.loads((ROOT / f"inputs-{p}.json").read_text())["views"]
            for row, spec in zip(rows, configurations(p), strict=True):
                for field, value in asdict(spec).items():
                    self.assertEqual(row[field], value)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a["anchor"], b["anchor"])
                self.assertEqual(a["focal"], b["focal"])
                self.assertNotEqual(a["rgb"], b["rgb"])

    def test_recompute_primary_endpoint(self):
        report = summarize(ROOT)
        archived = json.loads((ROOT / "summary.json").read_text())
        for policy, data in report["policies"].items():
            for k in ("regret", "accuracy"):
                self.assertAlmostEqual(data[k], archived["policies"][policy][k])
        for i, effect in enumerate(report["wide_minus_match"]["pools"]):
            self.assertAlmostEqual(effect, report["narrow_benefit"]["pools"][i] / 2)
            self.assertAlmostEqual(effect, archived["wide_minus_match"]["pools"][i])

    def test_post_hoc_controls_recover_training_only_cost(self):
        budget = json.loads((ROOT / "budget.json").read_text())
        reference = json.loads((ROOT / "reference.json").read_text())
        expected = json.loads((ROOT / "summary.json").read_text())["policies"]["train"]["pools"]
        for i, result in enumerate(reference["rows"]):
            self.assertEqual(result["pool"], STUDIES[i])
            self.assertAlmostEqual(result["costs"][i], expected[i])
            self.assertAlmostEqual(budget["summary"]["own_32"]["pools"][i], expected[i])
