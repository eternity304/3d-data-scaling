import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega"))


@unittest.skipUnless(AVAILABLE, "requires pilot environment")
class ScoreTests(unittest.TestCase):
    def test_numerical_pipeline(self):
        import torch
        from omega_pilot.benchmark import score, segment_response
        from omega_pilot.tda_run import Data, reference, gradient_matrix

        rng = torch.Generator().manual_seed(11)
        w = torch.randn(5, 4, dtype=torch.double, generator=rng)
        x = torch.randn(10, 4, 5, dtype=torch.double, generator=rng)
        y = torch.eye(3, dtype=torch.double).repeat(10, 3, 1, 1)
        data = Data(w, x[:8], y[:8], x[8:], y[8:])
        batches = torch.arange(8).repeat(2, 1).reshape(16, 1)
        a = data.x.flatten(0, 1)
        inputs = torch.linalg.eigh(a.T @ a).eigenvectors
        values, info = score(data, batches, inputs, 1)
        final = reference(data, batches, torch.ones(1, 8, dtype=w.dtype))
        grads = gradient_matrix(final, data.x, data.y)
        query = gradient_matrix(final, data.qx, data.qy)
        torch.testing.assert_close(torch.from_numpy(values["dot"]), grads @ query.T)
        self.assertLess(info["hvp_max_error"], 1e-10)
        self.assertEqual(set(values), {"cosine", "dot", "hvp", "hvp10", "ggn",
                                       "ekfac", "tracin", "trak", "source"})
        for value in values.values():
            self.assertEqual(value.shape, (8, 2))
        decay, gain = segment_response(torch.zeros(1), torch.ones(1))
        self.assertEqual(decay.item(), 1.)
        self.assertAlmostEqual(gain.item(), 8e-5)
