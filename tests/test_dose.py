import importlib.util
import unittest

import numpy as np

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega"))


@unittest.skipUnless(AVAILABLE, "requires pilot environment")
class DoseTests(unittest.TestCase):
    def setUp(self):
        import torch
        from omega_pilot.dose import Panel
        from omega_pilot.tda_run import Data
        rng = torch.Generator().manual_seed(53)
        self.w = torch.randn(7, 4, dtype=torch.double, generator=rng)
        self.delta = torch.randn(3, 7, 4, dtype=torch.double, generator=rng)*.001
        x = torch.randn(6, 4, 7, dtype=torch.double, generator=rng)
        target = torch.eye(3, dtype=torch.double).repeat(6, 3, 1, 1)
        self.data = Data(self.w, x, target, x[:2], target[:2])
        self.panel = Panel.anchored(x, target)

    def test_closed_form_first_step(self):
        import torch
        from omega_pilot.direction_run import direction
        from omega_pilot.rotation import optimizer
        w = self.w.clone().requires_grad_()
        g = self.delta[0].clone()
        g[0, 0] = 0.
        w.grad = g
        optimizer(w, "adamw").step()
        torch.testing.assert_close(w.detach()-self.w, direction(g, True), atol=1e-14, rtol=0)
        torch.testing.assert_close(-g, direction(g, False))

    def test_gradient_and_scaling(self):
        import torch
        from omega_pilot.dose import check_directions, gradients, lengths, match
        panels = (self.panel,)*3
        g = gradients(panels, self.w)
        self.assertLess(check_directions(panels, self.w, self.delta, g), 2e-7)
        scaled = match(self.delta, lengths(self.delta).flip(0))
        torch.testing.assert_close(lengths(scaled), lengths(self.delta).flip(0))
        with self.assertRaises(ValueError):
            match(self.delta*0, lengths(self.delta))

    def test_all_pairs_invariant_to_scale(self):
        import torch
        a, b = self.panel.errors(torch.stack([self.w, -2*self.w]))
        torch.testing.assert_close(a, b)

    def test_same_first_adam_direction_distinct_trajectories(self):
        import torch
        from omega_pilot.eth3d_prepare import fit, fit_steps
        ids = np.arange(6)[None]
        order = ids.reshape(3, 2)
        args = (self.data, ids, order)
        normal = list(fit_steps(*args))
        smaller = list(fit_steps(*args, rate_scale=.01))
        torch.testing.assert_close(normal[-1], fit(*args))
        torch.testing.assert_close(smaller[0]-self.w, .01*(normal[0]-self.w), atol=1e-14, rtol=1e-8)
        for w in fit_steps(*args, rate_scale=0):
            torch.testing.assert_close(w[0], self.w)
        with self.assertRaises(ValueError):
            list(fit_steps(*args, rate_scale=-1))
