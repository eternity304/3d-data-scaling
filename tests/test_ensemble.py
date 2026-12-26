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
