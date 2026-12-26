"""Reconstruct the finite comparisons independently using pair differences."""

import json
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np

from omega_pilot.order_panel import HELD_OUT, archive
from omega_pilot.regimes import configurations
from omega_pilot.tda_design import split

ROOT = Path(__file__).resolve().parents[1] / "research"
RESULTS = ROOT / "order-28394"


class OrderArchiveTests(unittest.TestCase):
    def test_recovery_from_order_pairs(self):
        actual, _, _ = archive(ROOT / "tda")
        result = json.loads((RESULTS / "effects.json").read_text())

        def differences(panel):
            d = np.stack([a-b for a, b in combinations(panel, 2)])
            return d - d.mean(1, keepdims=True)

        truth = differences(actual[1:])
        with np.load(RESULTS / "effects.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["seeds"], HELD_OUT)
            for name in ("early", "late", "fixed"):
                d = differences(f[name])
                recovered = 1 - np.sum((truth-d)**2) / np.sum(truth**2)
                self.assertAlmostEqual(recovered, result["metrics"][name]["recovery"], places=12)
        self.assertAlmostEqual(1., result["metrics"]["fixed"]["relative_variation"]
                               + result["metrics"]["fixed"]["relative_difference"]
                               + result["covariance_term"])

    def test_exposures_from_raw_ids(self):
        y, schedules, sets = archive(ROOT / "tda")
        recorded = json.loads((RESULTS / "exposure.json").read_text())
        train, _ = split()
        wide = {i for i, (p, j) in enumerate(train) if configurations(p)[j].baseline == .65}
        counts = []
        for schedule in schedules[1:]:
            batches = [set(b) for b in schedule[:8]]
            lookup = {i: b for b in batches for i in b}
            counts.append([sum(len((lookup[i] & wide)-set(ids)) for i in set(ids) & wide)
                           for ids in sets])

        def residual(values):
            x = np.asarray(values)
            return (x-x.mean(0)-x.mean(1, keepdims=True)+x.mean()).ravel()

        r = np.corrcoef(residual(counts), residual(y[1:].mean(2)))[0, 1]
        self.assertAlmostEqual(r, recorded["wide"]["epoch_correlations"][0], places=12)

    def test_original_losses_reproduced(self):
        checks = json.loads((RESULTS / "checks.json").read_text())
        self.assertEqual(set(map(int, checks)), set(HELD_OUT))
        self.assertLess(max(max(row.values()) for row in checks.values()), 1e-12)
