import importlib.util
import unittest

import numpy as np

from omega_pilot.regimes import configurations
from omega_pilot.tda_design import K, N, QUERIES, order, proponents, removals, split
from omega_pilot.tda_metrics import lds, qld, ranks


class AttributionTests(unittest.TestCase):
    def test_scene_disjoint_query_bank(self):
        train, queries = split()
        self.assertEqual((len(train), len(queries)), (256, 50))
        ids = {configurations(p)[i].seed for p, i in train}
        query = [configurations(p)[i] for p, i in queries]
        self.assertFalse(ids.intersection(x.seed for x in query))
        self.assertEqual(len({x.seed for x in query}), 50)
        self.assertEqual(sum(x.baseline == .1 for x in query), 25)

    def test_seed_and_intervention(self):
        bank = removals()
        self.assertEqual(len(set(map(tuple, bank))), 100)
        self.assertTrue((np.diff(bank, axis=1) > 0).all())
        self.assertTrue((np.sort(order(42).reshape(4, N), axis=1) == np.arange(N)).all())
        self.assertFalse(np.array_equal(order(42), order(43)))
        scores = np.zeros((N, QUERIES))
        scores[-1] = 1.
        self.assertTrue((proponents(scores) == [N-1, 0, 1]).all())

    def test_tied_ranks_and_query_aggregation(self):
        x = np.array([[1., 1.], [3., 3.], [3., 2.]])
        np.testing.assert_array_equal(ranks(x)[:, 0], [1, 2.5, 2.5])
        self.assertAlmostEqual(lds(x, x*[1, -1], 0)["lds"], 0.)
        with self.assertRaises(ValueError):
            lds(x, np.ones_like(x), 0)
        self.assertAlmostEqual(qld(np.array([2., -1.]), 0)["qld"], .5)

    def test_bootstrap(self):
        x = np.arange(100.).reshape(50, 2)
        np.testing.assert_allclose(lds(x, x, 100)["ci95"], [1., 1.])
        np.testing.assert_allclose(qld(np.full(50, .1), 100)["ci95"], [.1, .1])


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega")),
                     "requires VGGT-Ω environment")
class TrajectoryTests(unittest.TestCase):
    def test_toy_unroll_and_deletion(self):
        import torch
        from omega_pilot.tda_run import Data, reference, scores, train

        torch.manual_seed(255)
        x = torch.randn(10, 4, 8, dtype=torch.float64)
        w = torch.randn(8, 4, dtype=x.dtype)
        y = torch.eye(3, dtype=x.dtype).repeat(10, 3, 1, 1)
        data = Data(w, x[:8], y[:8], x[8:], y[8:])
        batches = torch.arange(8).reshape(2, 4).repeat(2, 1)
        scale = torch.ones(2, 8, dtype=x.dtype)
        scale[1, :K] = 0.
        torch.testing.assert_close(train(data, batches, scale), reference(data, batches, scale))
        methods, _ = scores(data, batches)
        np.testing.assert_array_equal(methods["wrong_query"][:, 1], methods["trajectory"][:, 0])
