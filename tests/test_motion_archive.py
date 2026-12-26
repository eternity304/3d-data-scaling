"""Recheck saved decisions and original-study agreement without model dependencies."""

import json
import unittest
from pathlib import Path
from statistics import mean

from omega_pilot.balance import ORDERS, arm_indices
from omega_pilot.regimes import STUDIES

ROOT = Path(__file__).resolve().parents[1] / "research"
RUN = ROOT / "motion-28374"
ORIGINAL = ROOT / "regimes-28370"


def rows(folder: Path, name: str) -> list[dict]:
    return [json.loads(line) for line in (folder / f"{name}.jsonl").read_text().splitlines()]


def excess(scores: list[float], errors: list[float]) -> float:
    choices = []
    for i in range(0, 48, 2):
        a, b = errors[i:i+2]
        x, y = scores[i:i+2]
        chosen = (a+b)/2 if x == y else (a if x > y else b)
        choices.append(chosen - min(a, b))
    return mean(choices)


class MotionArchiveTests(unittest.TestCase):
    def test_originals_reproduced(self):
        preds, actual = rows(RUN, "predictions"), rows(RUN, "outcomes")
        self.assertEqual(len(preds), 32)
        self.assertEqual(len(actual), 32)
        for p, y, old_p, old_y in zip(preds[:16], actual[:16], rows(ORIGINAL, "predictions"),
                                       rows(ORIGINAL, "outcomes"), strict=True):
            self.assertEqual(p["scores"][str(p["pool"])], old_p["scores"]["train"])
            self.assertEqual(y["synthetic"]["errors"], list(map(mean, old_y["angles"])))

    def test_corrected_costs(self):
        summary = json.loads((RUN / "summary.json").read_text())
        preds, actual = rows(RUN, "predictions"), rows(RUN, "outcomes")
        for domain in ("synthetic", "real"):
            effects = {}
            for pred, result in zip(preds, actual, strict=True):
                for key in ("pool", "order", "condition"):
                    self.assertEqual(pred[key], result[key])
                pool = pred["pool"]
                order = tuple(pred["order"])
                original = arm_indices(pool)
                self.assertEqual(pred["arms"], [[arm[4*j:4*j+4] for j in order] for arm in original])
                errors = result[domain]["errors"]
                costs = {int(s): excess(score, errors) for s, score in pred["scores"].items()}
                # Adjacent even/odd IDs share their assigned direction.
                matched = costs[pool ^ 1]
                other = mean(costs[i] for i in STUDIES if i//2 != pool//2)
                effects[pred["condition"], pool, order] = other - matched
            self.assertEqual(len(effects), 32)
            differences = [effects["varied", p, o] - effects["fixed", p, o]
                           for p in STUDIES for o in ORDERS]
            self.assertAlmostEqual(summary[domain]["contrast"], mean(differences), places=12)
