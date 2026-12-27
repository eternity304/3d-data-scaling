import unittest
from dataclasses import replace

import torch

from omega_pilot.support_panel import CONTROLS, LAYOUTS, WIDTH, intervene, panel
from omega_pilot.support_run import errors
from omega_pilot.transfer_design import CHECK, QUERY, STRATA, design


class SupportPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.truth = panel(LAYOUTS[:2])

    def test_protected_layouts(self):
        reserved = set(CHECK) | set(QUERY) | {row["layout"] for row in design()["train"]}
        self.assertFalse(set(LAYOUTS) & reserved)
        self.assertEqual(len(self.images), 2*WIDTH)
        for i, (axis, baseline, travel) in enumerate(STRATA):
            for j, sign in enumerate((-1, 1)):
                r = self.truth.rotation[2*i+j, 3]
                t = self.truth.translation[2*i+j, 3]
                center = -r.T @ t
                self.assertAlmostEqual(float(center[axis]), 1.25*baseline*travel/6, places=6)
                self.assertEqual(int(r[2, axis].sign()), sign*travel)

    def test_unchanged_anchor(self):
        x = self.images
        for mode in CONTROLS:
            y = intervene(x, mode)
            self.assertTrue(torch.equal(y[:, 0], x[:, 0]))
            if mode == "intact":
                self.assertTrue(torch.equal(x, y))
            elif mode == "mismatch":
                self.assertTrue(torch.equal(y[:WIDTH, 1:], x[WIDTH:, 1:]))
                self.assertTrue(torch.equal(y[WIDTH:, 1:], x[:WIDTH, 1:]))
            else:
                k = ("repeat", "redundant", "second", "third").index(mode)
                for j in range(1, 4):
                    self.assertTrue(torch.equal(y[:, j], x[:, k]))
        with self.assertRaises(ValueError):
            intervene(x[:WIDTH], "mismatch")

    def test_anchor_only_endpoint(self):
        target = self.truth
        depth = target.depth.clone()
        depth[:, 1:] *= 10
        self.assertTrue((errors(replace(target, depth=depth), target) == 0).all())
        depth[:, 0] *= 2
        result = errors(replace(target, depth=depth), target)
        torch.testing.assert_close(result[:, 0], target.points()[:, 0].norm(dim=-1).mean(1))
        self.assertTrue((result[:, 2] == 0).all())
