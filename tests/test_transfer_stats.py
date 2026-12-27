import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.drone_data import sha
from omega_pilot.motion_audit_plot import plot
from omega_pilot.transfer_design import CHECK, EVAL, N, SCORE, STRATA
from omega_pilot.transfer_geometry import pair, validate
from omega_pilot.transfer_metrics import QUERIES, predict
from omega_pilot.transfer_stats import competence, dose, replacement_screen, slope


class TransferStatsTests(unittest.TestCase):
    def test_motion_labels(self):
        path = Path(__file__).resolve().parents[1]/"research/transfer-v1/geometry.json"
        self.assertEqual(sha(path), "4bcb2565c07352dad6e8e1a2c78a8b5e26aa75c928546c78f4adeabae3ea574f")
        data = json.loads(path.read_text())
        research = path.parents[1]
        summary = json.loads((research/"uco-29523/summary.json").read_text())
        self.assertEqual(plot(summary, data), (research/"motion-audit.svg").read_text())
        scores = validate(data)
        self.assertEqual(scores.shape, (N, 2, QUERIES))
        np.testing.assert_allclose(pair(862000, 0, -1), data["query"][:2], atol=1e-6)
        data["query"].reverse()
        with self.assertRaises(ValueError):
            validate(data)

    def test_multiview_requirement(self):
        losses = {s: np.ones((len(SCORE+EVAL), len(CHECK), 2*len(STRATA)))
                  for s in ("intact", "repeat", "redundant", "mismatch")}
        self.assertFalse(competence(losses)["passed"])
        losses["intact"] *= .9
        self.assertTrue(competence(losses)["passed"])
        losses["intact"][0] = .96
        self.assertFalse(competence(losses)["passed"])

    def test_slope_and_screen(self):
        y = dose()[:, None]*np.tile([2., -1.], QUERIES//2)
        self.assertAlmostEqual(slope(y+100.), -3.)
        rng = np.random.default_rng(77)
        a = rng.normal(size=(N, 2, QUERIES))
        y += .01*predict(a[None], "replace")[0]
        scores = dict(tracin={s: a for s in SCORE},
                      cosine={s: -a for s in SCORE},
                      geometry={s: a for s in SCORE})
        result = replacement_screen(scores, {s: y for s in SCORE+EVAL}, draws=2)
        self.assertTrue(result["motion_pass"])
        self.assertFalse(result["attribution_pass"])
        self.assertEqual(result["intervals"]["vs_geometry"], [0., 0.])
