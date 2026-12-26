import copy
import unittest
from unittest.mock import patch

import torch

from omega_pilot.pretrain import BATCH, PEAK, STEPS, initialize, rate, require_trillium, schedule, update
from omega_pilot.pretrain_audit import substitute
from omega_pilot.pretrain_model import Geometry, metrics, quaternion_matrix


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_cluster_policy(self):
        for cluster in ("tidewater", "killarney", "", "trilliumfake", "grilliumfake", "grillium-other"):
            with patch.dict("os.environ", {"SLURM_CLUSTER_NAME": cluster}):
                with self.assertRaises(RuntimeError):
                    require_trillium()
        for cluster in ("trillium", "grillium"):
            with patch.dict("os.environ", {"SLURM_CLUSTER_NAME": cluster}):
                require_trillium()

    def test_unprojection(self):
        r = quaternion_matrix(torch.tensor([[[0., 0., 1.]]]))
        torch.testing.assert_close(r[0, 0], torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]))
        labels = Geometry(r, torch.tensor([[[1., 0., 0.]]]), torch.ones(1, 1, 8, 8), torch.ones(1))
        v = 4.5/64-.5
        torch.testing.assert_close(labels.points()[0, 0, 0], torch.tensor([v, 1-v, 1.]))

    def test_equal_tokens(self):
        for n in (200, 2000):
            indices = schedule(n, 77)
            self.assertEqual(indices.shape, (STEPS, BATCH))
            for epoch in indices.view(-1, n):
                torch.testing.assert_close(epoch.sort().values, torch.arange(n))
            torch.testing.assert_close(indices, schedule(n, 77))
        self.assertEqual(rate(50), PEAK)
        self.assertEqual(rate(STEPS), 0)

    def test_equivariance_and_restart(self):
        model, optimizer = initialize(1, "cpu")
        images = torch.rand(2, 4, 3, 64, 64)
        order = [0, 2, 3, 1]
        with torch.no_grad():
            y = model(images)
            permuted = model(images[:, order])
            torch.testing.assert_close(y.points()[:, order], permuted.points())
            for v in metrics(y, y).values():
                self.assertLess(v.abs().max(), 1e-5)
            target = model(1-images)
            variants = substitute(y, target)
            self.assertIs(variants["depth_only"].depth, y.depth)
            self.assertIs(variants["depth_only"].rotation, target.rotation)
            self.assertIs(variants["motion_only"].depth, target.depth)
            self.assertIs(variants["motion_only"].rotation, y.rotation)
        update(model, optimizer, images, target, 1)
        for p in model.parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
        other, opt = initialize(2, "cpu")
        other.load_state_dict(model.state_dict())
        opt.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        update(model, optimizer, images, target, 2)
        update(other, opt, images, target, 2)
        for a, b in zip(model.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
