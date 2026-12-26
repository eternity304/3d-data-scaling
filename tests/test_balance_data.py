import unittest

import numpy as np

from omega_pilot.balance_data import EVAL, GRID, SEEDS, TRAIN, schedules, sequences
from omega_pilot.pretrain import BATCH, STEPS


class BalanceDataTests(unittest.TestCase):
    def test_paired_epochs(self):
        for seed in SEEDS:
            plan = schedules(seed, len(TRAIN), BATCH, STEPS)
            control, balanced = plan["random"], plan["balanced"]
            np.testing.assert_array_equal(control//2, balanced//2)
            np.testing.assert_array_equal((balanced % 2).sum(1), BATCH//2)
            self.assertGreater((control % 2).sum(1).std(), 1)
            for orders in plan.values():
                for epoch in orders.reshape(-1, 2*len(TRAIN)):
                    np.testing.assert_array_equal(np.sort(epoch), np.arange(2*len(TRAIN)))
            np.testing.assert_array_equal(schedules(seed, len(TRAIN), BATCH, STEPS)["random"], control)

    def test_invalid_schedule(self):
        with self.assertRaises(ValueError):
            schedules(1, 5, 2, 3)

    def test_matched_examples(self):
        self.assertFalse(set(EVAL) & set(TRAIN))
        for seed in (TRAIN.start, TRAIN.start+1):
            a, b = sequences(seed, True)
            np.testing.assert_array_equal(a["order"], b["order"])
            np.testing.assert_array_equal(a["rgb"][0], b["rgb"][0])
            np.testing.assert_allclose(a["rotation"].transpose(0, 2, 1), b["rotation"])
            self.assertEqual(a["turn"], -b["turn"])
            self.assertEqual(a["focal"], b["focal"])
            for row in (a, b):
                self.assertEqual(np.sign(row["turn"])*row["travel"], row["arm"])
                self.assertEqual(row["order"][0], 0)
                self.assertEqual(row["rgb"].shape, (4, 3, 64, 64))
                self.assertGreater(row["depth"].min(), 0)
            self.assertFalse(np.array_equal(a["rgb"][1:], b["rgb"][1:]))

    def test_evaluation_grid(self):
        rows = sequences(EVAL.start, False)
        self.assertEqual(len(rows), len(GRID)*2)
        self.assertEqual(len({(r["baseline"], r["turn"], r["focal"], r["travel"])
                              for r in rows}), 32)
