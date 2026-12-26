import unittest

import numpy as np
import torch

from omega_pilot.patch_capture import attention, capture, retrieval
from omega_pilot.patch_geometry import COUNT, labels, patch_votes, shuffle_surfaces
from omega_pilot.patch_run import masks, measure
from omega_pilot.pretrain_model import SmallGeometry
from omega_pilot.scene import SceneViews, pose
from omega_pilot.stage1_panel import panel


class CorrespondenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_entire_patch_shift_and_occlusion(self):
        # A unit lateral move at z=8, f=64 is exactly one patch.
        depth = np.full((4, 64, 64), 8.)
        depth[3, :8, :8] = 3.
        views = SceneViews(None, depth, np.stack([pose(i, 0.) for i in (0, 1, 0, 1)]), 64.)
        result = labels(views, np.arange(4))
        np.testing.assert_equal(result[0, 1], [0, 64, 8])
        np.testing.assert_equal(result[0, 0], [-1, 0, 8])
        np.testing.assert_equal(result[1, :, 0], np.arange(COUNT))
        np.testing.assert_equal(result[2, 1], [-1, 0, 8])
        self.assertEqual(masks(result)["far"].sum(), 111)

    def test_appearance_and_ties(self):
        rgb = np.arange(2*4*3*64*64, dtype=np.uint8).reshape(2, 4, 3, 64, 64)
        rgb[1, :, 0] = 1
        swapped = shuffle_surfaces(rgb)
        np.testing.assert_equal(swapped[:, 0], rgb[:, 0])
        np.testing.assert_equal(swapped[:, 1:], rgb[::-1, 1:])
        np.testing.assert_equal(shuffle_surfaces(swapped), rgb)
        target = np.arange(COUNT)[None, :]
        credit, _ = retrieval(np.zeros((1, COUNT, COUNT)), target)
        np.testing.assert_equal(credit, np.full_like(credit, 1/64))
        frame = np.random.default_rng(0).integers(256, size=(3, 64, 64), dtype=np.uint8)
        votes = patch_votes(np.stack([frame, frame]))
        hits, flow = retrieval(votes, target)
        np.testing.assert_equal(hits, np.ones_like(hits))
        np.testing.assert_equal(flow, np.zeros_like(flow))

    def test_hooks_preserve_predictions_and_isolate_special_tokens(self):
        model = SmallGeometry(width=16, heads=2).eval()
        rgb = torch.rand(2, 4, 3, 64, 64)
        scores, cameras, output = capture(model, rgb)
        torch.testing.assert_close(output, model(rgb).rotation)
        detail, _, again = capture(model, rgb, detail=True)
        torch.testing.assert_close(output, again)
        individual = [detail[f"attention1_head{i}"] for i in (1, 2)]
        np.testing.assert_allclose(np.mean(individual, axis=0), scores["attention1"])
        self.assertFalse(np.allclose(scores["norm"], detail["norm"]))
        self.assertNotIn("cross4", scores)
        self.assertIn("cross4", cameras)
        self.assertNotIn("attention4", scores)
        self.assertEqual(scores["attention3"].shape, (2, 3, COUNT, COUNT))
        np.testing.assert_allclose(scores["attention1"].sum(-1), 1, atol=1e-6)
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()))
        qkv = torch.zeros(1, 4*(COUNT+3), 12)
        qkv[0, 3, 0] = 6
        qkv[0, 67+3+7, 4] = 6
        self.assertEqual(attention(qkv, 1)[0, 0, 0].argmax(), 7)

    def test_end_to_end_fixture(self):
        geo = []
        data = panel((750000,), on_geometry=lambda v, order: geo.append(labels(v, order)))
        geometry = np.repeat(np.stack(geo), 2, axis=0)
        self.assertTrue(all(mask.any() for mask in masks(geometry).values()))
        model = SmallGeometry(width=16, heads=2).eval()
        hits, motion, features = measure(data.rgb.numpy(), data, geometry, model)
        self.assertEqual(np.shape(hits["norm"]), (1, 5))
        self.assertEqual(np.shape(motion["embed"]), (1, 32))
        self.assertEqual(np.shape(features["norm"]), (1, 32, 16))
