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
