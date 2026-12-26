"""Independent metric checks from the sealed Stage 2.5 panels."""

import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.benchmark_analysis import JOBS, collect
from omega_pilot.ensemble_stats import schedule_bootstrap

ROOT = Path(__file__).resolve().parents[1] / "research"


def spearman(x, y):
    for matrix in (x, y):
        if (np.diff(np.sort(matrix, axis=0), axis=0) == 0).any():
            raise ValueError("unexpected ties")
    diff = x.argsort(0).argsort(0) - y.argsort(0).argsort(0)
    return 1 - 6 * (diff**2).sum(0).mean() / (len(x) * (len(x)**2 - 1))


class BenchmarkArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ROOT / "benchmark-summary.json").read_text())
        cls.sums, cls.bank, cls.changes, cls.means, cls.halves = collect(ROOT)

    def test_common_metrics(self):
        self.assertEqual(set(self.report["methods"]), set(self.means))
        self.assertEqual(len(self.means), 12)
        for key, row in self.report["methods"].items():
            with self.subTest(key=key):
                x, y = self.sums[key].mean(0), self.bank.mean(0)
                self.assertAlmostEqual(spearman(x, y), row["absolute"]["lds"]["estimate"])
                self.assertAlmostEqual(spearman(np.roll(x, -1, 1), y), row["shifted_lds"])
                x -= x.mean(1, keepdims=True)
                y -= y.mean(1, keepdims=True)
                self.assertAlmostEqual(spearman(x, y), row["centered_lds"])
                self.assertAlmostEqual(self.changes[key].mean(), row["absolute"]["qld"]["estimate"])
                self.assertAlmostEqual((self.changes[key]-self.changes["cosine"]).mean(),
                                       row["vs_cosine"]["qld"]["estimate"])
                left, right = [a.argsort(0)[-3:].T for a in self.halves[key]]
                count = sum(len(np.intersect1d(a, b)) for a, b in zip(left, right, strict=True))
                self.assertEqual(count, row["shared"])

    def test_numerical_audit(self):
        first, second = [json.loads((ROOT / p / "checks.json").read_text())["scoring"]
                         for p in JOBS]
        self.assertEqual(set(first), set(second))
        self.assertEqual(len(first), 16)
        for seed, row in first.items():
            self.assertLess(row["hvp_max_error"], 1e-10)
            for check in row["cg"].values():
                self.assertLessEqual(check["residual"], 1.01e-7)
            astra = second[seed]
            self.assertEqual(astra["damping"], row["damping"])
            self.assertLess(astra["ekfac_max_error"], 1e-12)
            self.assertEqual(len(astra["residuals"]), 17)
            self.assertLess(astra["residuals"][-1], astra["residuals"][0])

    def test_shared_bootstrap_draws(self):
        pred = self.sums["trak"]
        samples, _ = schedule_bootstrap({"first": pred, "second": pred}, self.bank, {}, draws=5)
        np.testing.assert_array_equal(samples["first"], samples["second"])
