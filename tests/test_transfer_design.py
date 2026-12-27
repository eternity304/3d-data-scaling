import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.transfer_design import (BATCH, CHECK, EPOCHS, EVAL, MASKS, METHODS, N, QUERY,
                                         REPLICATES, SCORE, STRATA, design, fingerprint)
from omega_pilot.transfer_metrics import QUERIES, evaluate, geometry, predict


class TransferTests(unittest.TestCase):
    def test_frozen_design(self):
        root = Path(__file__).resolve().parents[1]
        p = design()
        self.assertEqual(p, json.loads((root/"research/transfer-v1/design.json").read_text()))
        self.assertEqual(fingerprint(p), "3cd96ec940912fa3a54794f10e40791b39b17c4163cb6feed826eef2e6fd91cb")
        scenes = [v["layout"] for v in p["train"]] + list(CHECK) + list(QUERY)
        self.assertEqual(len(set(scenes)), len(scenes))
        self.assertTrue(set(SCORE).isdisjoint(EVAL))
        orders = set()
        for order in p["orders"].values():
            self.assertEqual(np.shape(order), (N*EPOCHS//BATCH, BATCH))
            for perm in np.reshape(order, (EPOCHS, N)):
                self.assertEqual(sorted(perm), list(range(N)))
                orders.add(tuple(perm))
        self.assertEqual(len(orders), len(SCORE+EVAL)*EPOCHS)
        bank = np.array(p["masks"])
        self.assertEqual(len(set(map(tuple, bank))), MASKS)
        self.assertTrue((bank//REPLICATES == np.arange(len(STRATA))).all())
        np.testing.assert_array_equal(np.bincount(bank.ravel()), np.full(N, 2))
        counts = (np.array([v["arm"] for v in p["train"]])[bank] == 1).sum(1)
        self.assertEqual(int((counts == 4).sum()), 16)
        self.assertEqual(set(counts), set(range(9)))

    def test_replacement_sign_and_geometry(self):
        a = np.ones((1, N, 2, 1))
        a[:, :, 1] = 3.
        self.assertTrue((predict(a, "remove") == 8).all())
        self.assertTrue((predict(a, "replace") == -16).all())
        g = np.array([[1, 1, 0, 0], [-1, 1, 0, 0]])
        s = geometry(g, g)
        self.assertEqual(s[0, 0], 1)
        self.assertGreater(s[0, 0], s[0, 1])

    def test_perfect_fit_can_reverse_across_runs(self):
        a = np.random.default_rng(132).normal(size=(N, 2, QUERIES))
        scores = {m: {s: a for s in SCORE} for m in METHODS}
        y = predict(a[None], "replace")[0]
        outcomes = {s: y if s in SCORE else -y for s in SCORE+EVAL}
        result = evaluate(scores, outcomes, "replace")["tracin"]
        self.assertAlmostEqual(result["within"][0]["lds"], 1.)
        self.assertAlmostEqual(result["transfer"]["lds"], -1.)
        self.assertAlmostEqual(result["transfer"]["balanced_lds"], -1.)
        self.assertLess(result["transfer"]["qld_lift"], 0)
        scores["tracin"][EVAL[0]] = a
        with self.assertRaises(ValueError):
            evaluate(scores, outcomes, "replace")
