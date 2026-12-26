import unittest

from omega_pilot.balance import ORDERS, PAIRS, POOLS, arm_indices, views


class BalanceTests(unittest.TestCase):
    def test_disjoint_scene_seeds(self):
        seeds = set()
        for pool in POOLS:
            samples = views(pool)
            ids = {v.seed for v in samples}
            self.assertEqual(len(ids), 24)
            self.assertTrue(ids.isdisjoint(seeds))
            seeds.update(ids)
            self.assertEqual([v.role for v in samples], ["train"]*32 + ["score"]*4 + ["dev"]*4)

    def test_every_batch_and_complement(self):
        for pool in POOLS:
            rows = arm_indices(pool)
            self.assertEqual(len(set(map(tuple, rows))), 2 * PAIRS)
            self.assertEqual(rows, arm_indices(pool))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual([i ^ 1 for i in a], b)
                for order in ORDERS:
                    self.assertEqual(sorted(order), list(range(4)))
                    for block in order:
                        for row in (a, b):
                            chunk = row[4*block:4*block+4]
                            self.assertEqual([i//2 for i in chunk], list(range(4*block, 4*block+4)))
                            self.assertEqual(sum(i % 2 for i in chunk), 2)
