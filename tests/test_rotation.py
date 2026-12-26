import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega"))


@unittest.skipUnless(AVAILABLE, "requires pilot environment")
class RotationTests(unittest.TestCase):
    def setUp(self):
        import torch
        from omega_pilot.balance import arm_indices
        rng = torch.Generator().manual_seed(314)
        w = torch.randn(17, 4, generator=rng)
        x = torch.randn(40, 4, 17, generator=rng)
        x[..., -1] = 1
        self.data = dict(weights=w, features=x, target=torch.eye(3).repeat(40, 3, 1, 1),
                         visibility=torch.zeros(40), yaw=torch.zeros(40))
        self.indices = torch.tensor(arm_indices(0)).reshape(-1, 4, 4)

    def test_independent_replay(self):
        import torch
        from omega_pilot.rotation import intervene
        for method in ("sgd", "adamw"):
            batch = intervene(self.data, self.indices, method)
            single = intervene(self.data, self.indices[:1], method)
            for step in ("1", "4"):
                torch.testing.assert_close(torch.tensor(batch[step][0]), torch.tensor(single[step][0]))

    def test_prediction_does_not_see_development_inputs(self):
        import torch
        from omega_pilot.rotation import forecast, gradients
        _, q = gradients(self.data)
        original = forecast(self.data, self.indices, "adamw", q)
        self.data["features"][36:] *= -2
        self.assertEqual(original, forecast(self.data, self.indices, "adamw", q))
        self.assertEqual(original["4"]["matched"], original["4"]["other_query"])
        self.assertTrue(torch.isfinite(torch.tensor(original["4"]["dot"])).all())

    def test_single_step_matches_local_derivative(self):
        import torch
        from omega_pilot.rotation import forecast, gradients, intervene
        _, q = gradients(self.data)
        for method in ("sgd", "adamw"):
            pred = forecast(self.data, self.indices, method, q)["1"]["matched"]
            post = torch.tensor(intervene(self.data, self.indices, method)["1"])[:, :4].mean(1)
            diff = torch.tensor(pred) + post
            self.assertLess(float(diff.std()), float(post.std()) * 0.05)
