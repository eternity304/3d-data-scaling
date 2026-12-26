import importlib.util
import unittest

import numpy as np

from omega_pilot.order_panel import centered, components, interaction
from omega_pilot.order_response import coefficients, predict, project, response


class PanelTests(unittest.TestCase):
    def test_common_order_shifts(self):
        panel = np.arange(12.).reshape(3, 4, 1)
        self.assertEqual(components(panel)["signal_share"], 1.)
        np.testing.assert_array_equal(interaction(panel), 0.)
        self.assertGreater(components(panel)["shift_variance"], 0.)

    def test_negative_signal_visible(self):
        panel = np.array([[[-1.], [1.]], [[1.], [-1.]]])
        result = components(panel)
        self.assertEqual(result["signal_share"], -1.)
        self.assertEqual(result["nonpositive_queries"], 1)
        self.assertEqual(result["order_variance"], 2.)

    def test_variance_identity(self):
        rng = np.random.default_rng(62)
        panel = rng.normal(size=(5, 100, 50))
        result = components(panel)
        self.assertAlmostEqual(result["signal"]+result["mean_noise"],
                               (centered(panel).mean(0)**2).mean())
        self.assertAlmostEqual(result["order_variance"]+result["shift_variance"],
                               panel.var(0, ddof=1).mean())
        with self.assertRaises(ValueError):
            components(panel[:1])


class ResponseTests(unittest.TestCase):
    def test_bias_correction(self):
        for beta in (.9, .999):
            a = coefficients(32, beta)
            np.testing.assert_allclose(a.sum(1), 1.)
            self.assertEqual(a[0, 31], 0.)
            self.assertAlmostEqual(a[-1, 0], (1-beta)*beta**31/(1-beta**32))
        np.testing.assert_allclose(response(np.zeros((1, 2))).full, 1e8)

    def test_control_identity(self):
        rng = np.random.default_rng(16)
        g, q = rng.normal(size=(8, 6)), rng.normal(size=(2, 6))
        schedules = np.stack([rng.permutation(8).reshape(4, 2) for _ in range(3)])
        forecast, epochs = predict(g, q, schedules, np.array([[2, 3], [1, 6]]), .1)
        np.testing.assert_allclose(forecast["matched"], epochs.sum(1))
        np.testing.assert_array_equal(forecast["wrong_order"][2], forecast["matched"][0])
        with self.assertRaises(ValueError):
            project(g, q, np.zeros((4, 2), int), np.ones((4, 6)), 1.)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_weight_derivatives(self):
        import torch

        rng = np.random.default_rng(113)
        g, q = rng.normal(size=(8, 5)), rng.normal(size=(3, 5))
        batches = np.stack([rng.permutation(8) for _ in range(3)]).reshape(-1, 2)
        alpha = torch.ones(len(g), dtype=torch.double, requires_grad=True)
        grad = (torch.from_numpy(g)*alpha[:, None])[batches].mean(1)
        m = v = update = 0.
        for t, x in enumerate(grad, 1):
            m, v = .9*m + .1*x, .999*v + .001*x.square()
            update = update + .01*m/(1-.9**t)/((v/(1-.999**t)).sqrt()+1e-8)
        expected = [torch.autograd.grad(y, alpha, retain_graph=True)[0].numpy()
                    for y in torch.from_numpy(q) @ update]
        derivative = response(g[batches].mean(1)).full
        result = project(g, q, batches, derivative, .01)
        np.testing.assert_allclose(result.sum(0), np.array(expected).T, atol=1e-12, rtol=1e-10)


class HybridTests(unittest.TestCase):
    def test_substitution_matches_whole_schedule(self):
        from omega_pilot.order_context import restore_rows

        rng = np.random.default_rng(982)
        background = rng.normal(size=(32, 9))
        replacement = rng.normal(size=(32, 9))
        hybrid = restore_rows(background, replacement)
        for t, row in enumerate(replacement):
            schedule = background.copy()
            schedule[t] = row
            np.testing.assert_allclose(hybrid[t], response(schedule).full[t],
                                       rtol=1e-10, atol=1e-11)

    def test_same_batch_recovered(self):
        from omega_pilot.order_context import restore_rows

        x = np.random.default_rng(6).normal(size=(12, 8))
        np.testing.assert_allclose(restore_rows(x, x), response(x).full, atol=1e-10)


class ExposureTests(unittest.TestCase):
    def test_shared_batch_excludes_all_deletions(self):
        from omega_pilot.order_exposure import exposure

        schedule = np.tile(np.arange(8).reshape(1, 2, 4), (1, 4, 1))
        wide = np.arange(8) % 2 == 1
        removed = np.array([[1, 2, 5], [1, 3, 4]])
        observed = exposure(schedule, removed, wide, False)
        np.testing.assert_array_equal(observed[0, 0], [3, 2])
        np.testing.assert_array_equal(exposure(schedule, removed, wide, True)[0, 0], [2, 0])

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega")),
                         "requires VGGT-Ω environment")
    def test_intervention_identity_and_windows(self):
        import torch
        from omega_pilot.order_intervention import path
        from omega_pilot.tda_run import Data, reference, query_loss

        torch.manual_seed(47)
        x = torch.randn(10, 4, 8, dtype=torch.float64)
        w = torch.randn(8, 4, dtype=x.dtype)
        y = torch.eye(3, dtype=x.dtype).repeat(10, 3, 1, 1)
        data = Data(w, x[:8], y[:8], x[8:], y[8:])
        batches = torch.arange(8).reshape(2, 4).repeat(4, 1)
        mask = torch.ones(1, 8, dtype=x.dtype)
        baseline, denom = path(data, batches, mask, "full")
        torch.testing.assert_close(baseline, path(data, batches, mask, "fixed", denom)[0])
        mask[0, 1] = 0.
        torch.testing.assert_close(path(data, batches, mask, "full")[0],
                                   query_loss(data, reference(data, batches, mask)))
        # Check exactly which epoch uses a zero weight by expanding the tuple IDs.
        expanded = Data(w, data.x.repeat(4, 1, 1), data.y.repeat(4, 1, 1, 1), data.qx, data.qy)
        for mode, slots in (("early", [1]), ("late", [9, 17, 25])):
            explicit = torch.ones(1, 32, dtype=x.dtype)
            explicit[0, slots] = 0.
            oracle = reference(expanded, torch.arange(32).reshape(8, 4), explicit)
            torch.testing.assert_close(path(data, batches, mask, mode)[0], query_loss(data, oracle))
