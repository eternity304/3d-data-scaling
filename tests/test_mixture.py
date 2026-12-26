import unittest

import numpy as np

from omega_pilot.balance import arm_indices
from omega_pilot.mixture import N_PAIRS, assignments, permutations
from omega_pilot.mixture_analysis import analyze_row, measure, mix
from omega_pilot.motion import CHANGED


class MixtureTests(unittest.TestCase):
    def test_unseen_and_balanced(self):
        for p in CHANGED:
            arms = np.asarray(assignments(p))
            self.assertEqual(arms.shape, (2*N_PAIRS, 16))
            seen = set(map(tuple, arm_indices(p)))
            self.assertFalse(seen.intersection(map(tuple, arms)))
            self.assertEqual(len(set(map(tuple, arms))), 2*N_PAIRS)
            self.assertTrue((arms // 2 == np.arange(16)).all())
            self.assertTrue((arms[::2] ^ 1 == arms[1::2]).all())
            self.assertTrue(((arms.reshape(-1, 4) % 2).sum(-1) == 2).all())

    def test_nested_queries(self):
        for pool in CHANGED:
            self.assertTrue(all(sorted(d) == list(range(16)) for d in permutations(pool)))
            self.assertEqual(permutations(pool), permutations(pool))

    def test_mixed_error_before_selection(self):
        x = np.array([1., 4.]*4)
        y = np.array([6., 1.]*4)
        result = measure(-x, mix(x, y, 4))
        self.assertEqual(result, dict(pair=1., eight=1., hit=0.))
        with self.assertRaises(ValueError):
            mix(x, y, -1)

    def test_uniform_ties(self):
        loss = np.arange(8.)
        self.assertEqual(measure(np.zeros(8), loss), dict(pair=.5, eight=3.5, hit=.5))
        stacked = np.stack([-loss, loss])
        self.assertEqual(measure(stacked, loss), measure(np.zeros(8), loss))
        with self.assertRaises(ValueError):
            measure(np.full(8, np.nan), loss)

    def test_full_budget_matches_direct(self):
        rng = np.random.default_rng(77)
        scores = {k: rng.normal(size=(8, 16)) for k in ("fixed", "varied")}
        scores.update({k: rng.normal(size=8) for k in ("train", "turn", "visibility", "norm")})
        result = analyze_row(scores, dict(fixed=np.arange(8.), varied=np.arange(8.)[::-1]), 12)
        for policy in ("weighted", "equal"):
            for metric, direct in result["main"][policy].items():
                self.assertAlmostEqual(result["budget"][16][policy][metric], direct)
        self.assertEqual(result["grid"][4]["weighted"], result["grid"][4]["equal"])
