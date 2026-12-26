import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega"))


@unittest.skipUnless(AVAILABLE, "requires pilot environment")
class CrossoverTests(unittest.TestCase):
    def test_same_scenes_and_swapped_roles(self):
        import torch
        from omega_pilot.crossover import query_sets

        caches = []
        for p in range(4):
            values = torch.arange(40) + p*100
            caches.append(dict(features=values, target=values, weights=torch.ones(1)))
        narrow = query_sets(3, caches, 0)
        wide = query_sets(3, caches, 1)
        reverse = query_sets(3, caches, 1, reverse=True)
        for field in ("features", "target"):
            self.assertEqual(narrow[field][:32].tolist(), list(range(300, 332)))
            self.assertEqual(narrow[field][32:].tolist(), list(range(0, 32, 2)))
            self.assertEqual(wide[field][32:].tolist(), list(range(1, 32, 2)))
            self.assertEqual(reverse[field][32:40].tolist(), wide[field][40:].tolist())
            self.assertEqual(reverse[field][40:].tolist(), wide[field][32:40].tolist())

    def test_query_gradient_excludes_evaluation(self):
        import torch
        from omega_pilot.crossover import query_gradient

        rng = torch.Generator().manual_seed(123)
        data = dict(weights=torch.randn(17, 4, generator=rng),
                    features=torch.randn(48, 4, 17, generator=rng),
                    target=torch.eye(3).repeat(48, 3, 1, 1))
        before = query_gradient(data)
        data["features"][40:] = 0
        torch.testing.assert_close(before, query_gradient(data))
