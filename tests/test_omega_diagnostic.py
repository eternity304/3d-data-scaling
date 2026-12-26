import importlib.util
import unittest

import numpy as np
import torch

from omega_pilot.omega_diagnostic import (COUNT, FRAMES, LAYERS, SIDE, observe, pose_errors,
                                          relative_poses, score_affinity)
from omega_pilot.omega_prepare import inputs
from omega_pilot.scene import pose


class NativeDiagnosticsTests(unittest.TestCase):
    def test_ties_and_rank(self):
        centers = torch.tensor([[0., 0.], [2., 0.], [4., 0.]])
        x = torch.tensor([[3., 3., 1.], [4., 2., 1.]])
        score = score_affinity(x, torch.tensor([0, 2]), centers[[0, 2]], centers)
        torch.testing.assert_close(score, torch.tensor([[.5, 1, 2/3, 1.], [0., 1, 1/3, 4.]]))

    def test_reference_frame(self):
        truth = np.stack([pose(0., 0.), pose(.3, .15)])
        change = np.eye(4)
        change[:3] = pose(.1, -.17)
        transformed = truth @ change
        np.testing.assert_allclose(relative_poses(transformed), truth, atol=1e-12)
        np.testing.assert_allclose(pose_errors(transformed, truth)[0, :2], 0, atol=1e-10)

    def test_appearance(self):
        clip = dict(rgb=np.zeros((4, 3, 3, 3), dtype=np.uint8),
                    swap=np.full((3, 3, 3, 3), 255, dtype=np.uint8))
        self.assertEqual(inputs(clip, True)[0].sum(), 0)
        self.assertEqual(inputs(clip, True)[1:].min(), 1)
        self.assertEqual(inputs(clip, False).max(), 0)

    @unittest.skipUnless(importlib.util.find_spec("vggt_omega"), "requires pinned upstream")
    def test_native_model_shape(self):
        from vggt_omega.models import VGGTOmega

        with torch.device("meta"):
            model = VGGTOmega(autocast=False).eval().requires_grad_(False).to("meta")
            layers, pose_enc = observe(model, torch.empty(FRAMES, 3, SIDE, SIDE))
        self.assertEqual(tuple(layers), LAYERS)
        self.assertEqual(pose_enc.shape, (1, 4, 9))
        self.assertTrue(all(x.shape == (1, FRAMES, COUNT, 1024) for x in layers.values()))
        self.assertFalse(any(m._forward_hooks for m in model.modules()))
