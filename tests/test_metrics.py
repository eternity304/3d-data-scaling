"""Known-angle and scale tests for the same readouts used on the GPU."""

import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(name) for name in ("torch", "vggt_omega"))


@unittest.skipUnless(AVAILABLE, "requires pilot environment and upstream PYTHONPATH")
class MetricTests(unittest.TestCase):
    def test_known_angle_and_depth_scale(self):
        import torch
        from omega_pilot.model import Cached, measurements

        rotations = torch.eye(3).repeat(2, 1, 1)
        depth = torch.tensor([[[0., 2.]], [[4., 2.]]])
        sample = Cached(torch.empty(0), torch.empty(0), rotations, depth)
        prediction = rotations.clone()
        prediction[1] = torch.tensor([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])

        def outputs(_):
            return prediction, (3 * depth).clamp_min(1).log()

        metrics = measurements(outputs, sample)
        self.assertAlmostEqual(metrics["rotation_deg"].item(), 90)
        self.assertAlmostEqual(metrics["rotation_loss"].item(), 2)
        self.assertLess(metrics["depth_absrel"].item(), 1e-6)
        self.assertLess(metrics["depth_loss"].item(), 1e-10)

    def test_dot_direction_by_finite_difference(self):
        import torch
        from omega_pilot.run import gradient

        head = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[0.2, -0.3]]))
        train = torch.tensor([1., 2.], dtype=torch.float64)
        query = torch.tensor([-1., 1.], dtype=torch.float64)
        loss = head(query).square().sum()
        d_train = gradient(head, head(train).square().sum())
        prediction = d_train.dot(gradient(head, loss))
        step = 1e-7
        with torch.no_grad():
            head.weight.sub_(step * d_train)
            improvement = loss - head(query).square().sum()
        self.assertAlmostEqual(prediction.item(), (improvement / step).item(), places=6)
