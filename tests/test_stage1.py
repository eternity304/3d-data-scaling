import unittest

import numpy as np
import torch

from omega_pilot.pretrain_model import SmallGeometry
from omega_pilot.scene import render
from omega_pilot.stage1_panel import GRID, LEVELS, SEEDS, panel, path_coefficients
from omega_pilot.stage1_run import evaluate, feature_contrasts


class MotionPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = panel(SEEDS[:2])

    def test_axis_reversal_and_visibility(self):
        data = self.data
        truth = path_coefficients(data.truth, data.axis, data.steps).reshape(2, *GRID, 2)
        for i, baseline in enumerate(LEVELS[0]):
            for j, turn in enumerate(LEVELS[1]):
                for k, s in enumerate(LEVELS[2]):
                    for l, t in enumerate(LEVELS[3]):
                        np.testing.assert_allclose(truth[:, i, j, k, l, :, 0], baseline*s, atol=1e-6)
                        np.testing.assert_allclose(truth[:, i, j, k, l, :, 1], turn*t, atol=1e-6)
        self.assertTrue(((data.visibility >= 0) & (data.visibility <= 1)).all())
        np.testing.assert_equal(data.visibility[::2], data.visibility[1::2])

    def test_texture_does_not_change_geometry(self):
        a = render(750000, .4, 64)
        b = render(750000, .4, 64, texture_seed=42)
        np.testing.assert_equal(a.depth, b.depth)
        np.testing.assert_equal(a.poses, b.poses)
        self.assertEqual(a.focal, b.focal)
        self.assertFalse(np.array_equal(a.rgb, b.rgb))

    def test_attention_isolation(self):
        model = SmallGeometry(width=16, heads=2).eval()
        with torch.inference_mode():
            x = self.data.rgb[:2].float()/255
            torch.testing.assert_close(model(x).points(), model(x, mix_views=True).points())
            y = x.clone()
            y[:, 1:] = 1-x[:, 1:]
            a = model(x, mix_views=False)
            b = model(y, mix_views=False)
            torch.testing.assert_close(a.depth[:, 0], b.depth[:, 0])
            self.assertGreater((model(x).depth[:, 0]-model(y).depth[:, 0]).abs().max(), 0)
            isolated = evaluate(model, self.data, False, batch=13)
            self.assertLess(isolated["anchor_variation"].max(), 1e-5)
            self.assertEqual(isolated["texture_depth"].shape, (2, 2, 2, 2, 2))
            self.assertFalse(model.norm._forward_hooks)

    def test_token_contrast(self):
        truth = path_coefficients(self.data.truth, self.data.axis, self.data.steps)
        stats = feature_contrasts(truth)
        np.testing.assert_allclose(stats["travel_contrast"], [[.88, 0]]*2, atol=1e-6)
        np.testing.assert_allclose(stats["turn_contrast"], [[0, .18]]*2, atol=1e-6)
        np.testing.assert_allclose(stats["texture_rms"], 0)
