import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.ensemble import EVALUATION, METHODS, SCORING, design, policies, selections
from omega_pilot.tda_design import N, QUERIES, REPEAT_SEEDS, SEEDS, order, removals

PREVIOUS = Path(__file__).resolve().parents[1] / "research/tda"


class EnsembleTests(unittest.TestCase):
    def test_disjoint_orders_and_unseen_bank(self):
        plan = design(PREVIOUS)
        orders = [np.array(v) for v in plan["orders"].values()]
        self.assertEqual(len(set(SCORING + EVALUATION)), 32)
        self.assertEqual(len({x.tobytes() for x in orders}), 32)
        old = {order(s).tobytes() for s in SEEDS + REPEAT_SEEDS}
        for x in orders:
            self.assertNotIn(x.tobytes(), old)
            self.assertTrue((np.sort(x.reshape(4, -1), axis=1) == np.arange(N)).all())
        forbidden = set(map(tuple, removals()))
        for ids in json.loads((PREVIOUS/"original/top.json").read_text()).values():
            forbidden.update(tuple(sorted(row)) for row in ids)
        fresh = {tuple(sorted(row)) for row in plan["removed"]}
        self.assertEqual(len(fresh), 100)
        self.assertFalse(forbidden & fresh)

    def test_average_before_ranking(self):
        scores = np.zeros((len(SCORING), N, QUERIES))
        scores[0, 0] = 100.
        scores[1:, 1] = 1.
        scores[:, 2, 1] = 10.
        members = dict.fromkeys(METHODS, scores)
        results = policies(members)
        top = selections(members)
        self.assertEqual(results["trajectory"][0, 0], 6.25)
        self.assertEqual(top["trajectory"][0, 0], 0)
        self.assertEqual(top["trajectory_wrong"][0, 0], 2)
        self.assertEqual(top["cosine_b"][0, 0], 1)
        np.testing.assert_allclose(results["cosine"],
                                   .5*(results["cosine_a"] + results["cosine_b"]))


class UncertaintyTests(unittest.TestCase):
    def test_rank_pairs(self):
        from omega_pilot.ensemble_stats import standardized_ranks, correlations
        from omega_pilot.tda_metrics import lds

        x = np.random.default_rng(7).normal(size=(5, 10, 6))
        x[1, 3] = x[1, 4]
        y = x[::-1]
        observed = correlations(standardized_ranks(x), standardized_ranks(y))
        expected = [lds(a, b, 0)["lds"] for a, b in zip(x, y, strict=True)]
        np.testing.assert_allclose(observed, expected, atol=1e-14)
        with self.assertRaises(ValueError):
            standardized_ranks(np.zeros_like(x))

    def test_bootstrap_uses_independent_panels_and_paired_methods(self):
        from omega_pilot.ensemble_stats import SCHEDULE_SEED, schedule_bootstrap
        from omega_pilot.tda_metrics import lds

        generator = np.random.default_rng(5)
        x = generator.normal(size=(4, 15, 8))
        y = generator.normal(size=(5, 15, 8))
        target = y.mean(1)
        summary, changes = schedule_bootstrap(dict.fromkeys(METHODS, x), y,
                                              dict.fromkeys(METHODS, target), draws=6)
        np.testing.assert_array_equal(summary["trajectory"], summary["cosine"])
        rng = np.random.default_rng(SCHEDULE_SEED)
        scoring = rng.integers(4, size=(6, 4))
        testing = rng.integers(5, size=(6, 5))
        for j, (s, t) in enumerate(zip(scoring, testing, strict=True)):
            pred, actual = x[s].mean(0), y[t].mean(0)
            self.assertAlmostEqual(summary["trajectory"][j], lds(pred, actual, 0)["lds"])
            self.assertAlmostEqual(changes["trajectory"][j], target[t].mean())
            singles = [lds(x[i], actual, 0)["lds"] for i in s]
            self.assertAlmostEqual(summary["cosine_single"][j], np.mean(singles))
            self.assertAlmostEqual(summary["trajectory_wrong"][j],
                                   lds(np.roll(pred, -1, 1), actual, 0)["lds"])

    def test_blocks_exhaust_scorers(self):
        from omega_pilot.ensemble_analysis import curve
        from omega_pilot.tda_metrics import lds

        x = np.random.default_rng(7).normal(size=(16, 30, 6))
        y = x.mean(0)
        rows = curve(x, y)
        for n, row in rows.items():
            self.assertEqual(len(row["blocks"])*n, 16)
        self.assertAlmostEqual(rows[16]["mean"], 1.)
        self.assertAlmostEqual(rows[1]["mean"], np.mean([lds(v, y, 0)["lds"] for v in x]))
