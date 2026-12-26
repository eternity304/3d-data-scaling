import unittest

from omega_pilot.design import TRAIN, assignments, complement, validate_splits

try:
    import numpy as np
except ImportError:
    np = None


class DesignTests(unittest.TestCase):
    def test_no_duplicate_scene(self):
        with self.assertRaises(ValueError):
            validate_splits((1, 2), (2, 3))

    def test_balance(self):
        masks = assignments()
        arms = masks + [complement(m) for m in masks]
        self.assertEqual(len(set(arms)), 16)
        self.assertEqual(list(map(sum, zip(*arms))), [8] * len(TRAIN))


@unittest.skipIf(np is None, "requires pilot environment")
class GeometryTests(unittest.TestCase):
    def test_sign_and_units(self):
        from omega_pilot.scene import pose, project
        point = np.array([0.0, 0.0, 4.0])
        np.testing.assert_allclose(project(point, pose(0.5, 0), 80), [-10, 0, 4])
        np.testing.assert_allclose(project(point * 2, pose(1, 0), 80), [-10, 0, 8])
        self.assertGreater(project(point, pose(-0.5, 0), 80)[0], 0)

    def test_visibility(self):
        from omega_pilot.scene import SceneViews, overlap, pose
        # One column exits left and another hits an occluder.
        z = np.full((2, 8, 8), 4.0)
        z[1, :, 3] = 2.0
        data = SceneViews(np.zeros((2, 3, 8, 8)), z, np.stack([pose(0, 0), pose(0.5, 0)]), 8)
        self.assertEqual(overlap(data), 0.75)
        z[0] = 0.0
        with self.assertRaises(ValueError):
            overlap(data)

    def test_shared_anchor_and_replay(self):
        from omega_pilot.scene import render
        a, b, replay = [render(100, baseline, 64) for baseline in (0.1, 0.65, 0.1)]
        for name in ("rgb", "poses", "depth"):
            x, y = getattr(a, name), getattr(b, name)
            np.testing.assert_array_equal(x, getattr(replay, name))
            np.testing.assert_array_equal(x[0], y[0])
            self.assertFalse(np.array_equal(x[1:], y[1:]))


class ReplicationTests(unittest.TestCase):
    def test_fresh_data_and_masks(self):
        from omega_pilot.design import PLANS
        a, b = PLANS.values()
        validate_splits(a.train, a.score, a.dev, b.train, b.score, b.dev)
        self.assertTrue(set(assignments(a)).isdisjoint(assignments(b)))
