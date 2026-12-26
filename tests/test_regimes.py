import importlib.util
import unittest

from omega_pilot.balance import arm_indices
from omega_pilot.regimes import STUDIES, configurations, query_indices

TORCH = all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega"))


class RegimeTests(unittest.TestCase):
    def test_independent_pools_and_paired_queries(self):
        used = set()
        for pool in STUDIES:
            views = configurations(pool)
            self.assertEqual(len(views), 64)
            for a, b in zip(views[::2], views[1::2], strict=True):
                self.assertEqual((a.seed, a.role), (b.seed, b.role))
                self.assertLess(a.baseline, b.baseline)
                self.assertNotIn(a.seed, used)
                used.add(a.seed)
            queries = query_indices(pool)
            self.assertEqual(queries["train"], list(range(32)))
            scene_ids = {v.seed for v in views if v.role == "score"}
            for label in ("narrow", "wide", "mixed"):
                indices = queries[label]
                self.assertEqual(len(indices), 8)
                self.assertEqual({views[i].seed for i in indices}, scene_ids)
            self.assertEqual(sum(i % 2 for i in queries["mixed"]), 4)

    def test_balance(self):
        for pool in STUDIES:
            arms = arm_indices(pool)
            self.assertEqual(len(set(map(tuple, arms))), 48)
            for a, b in zip(arms[::2], arms[1::2], strict=True):
                self.assertEqual([i ^ 1 for i in a], b)
                for start in range(0, 16, 4):
                    self.assertEqual(sum(i % 2 for i in a[start:start+4]), 2)

    @unittest.skipUnless(TORCH, "requires pilot environment")
    def test_no_leakage(self):
        import torch
        from omega_pilot.regime_run import partition, predict
        rng = torch.Generator().manual_seed(5)
        data = dict(features=torch.randn(64, 4, 17, generator=rng),
                    target=torch.eye(3).repeat(64, 3, 1, 1),
                    weights=torch.randn(17, 4, generator=rng))
        arms = torch.tensor(arm_indices(10)).reshape(-1, 4, 4)
        original = predict(partition(data, False), 10, arms)
        data["features"][48:] = torch.nan
        self.assertEqual(original, predict(partition(data, False), 10, arms))
        data["features"][48:] = 1.
        data["features"][32:48] = torch.nan
        self.assertTrue(torch.isfinite(partition(data, True)["features"]).all())
        self.assertEqual(original["train"], predict(partition(data, False), 10, arms)["train"])
