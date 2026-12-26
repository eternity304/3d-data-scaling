import importlib.util
import unittest

import numpy as np

from omega_pilot.eth3d import WINDOWS, camera_at
from omega_pilot.motion import AXES, CHANGED, PATHS, relation, views
from omega_pilot.scene import CameraPath, overlap, pose, project, render


class PathTests(unittest.TestCase):
    def test_original_geometry(self):
        cameras, _ = CameraPath().cameras(.65, 4.)
        for camera, step in zip(cameras, (0., -1., .55, 1.25), strict=True):
            x = step * .65
            np.testing.assert_array_equal(camera, pose(x, -np.arctan(x / 4.)))

    def test_look_at_and_visibility(self):
        anchor = render(11100, .1, 96)
        for axis in AXES:
            path = CameraPath(axis, focus=4.)
            cameras, centers = path.cameras(.65, 5.)
            np.testing.assert_allclose(centers[1, :2], -.65*np.array(axis))
            for camera, center in zip(cameras, centers, strict=True):
                self.assertAlmostEqual(np.linalg.det(camera[:, :3]), 1.)
                np.testing.assert_allclose(camera[:, :3] @ center, -camera[:, 3])
                pixel = project(np.array([0., 0., 4.]), camera, 416.)
                np.testing.assert_allclose(pixel[:2], 0., atol=1e-12)
                self.assertGreater(pixel[2], 0.)
            narrow, wide = (render(11100, b, 96, path=path) for b in (.1, .65))
            np.testing.assert_array_equal(anchor.rgb[0], wide.rgb[0])
            self.assertGreater(overlap(narrow), overlap(wide))
            self.assertGreater(overlap(wide), .75)

    def test_independent_rotation(self):
        pure, _ = CameraPath(turn=.08).cameras(0., 4.)
        np.testing.assert_array_equal(pure[:, :, 3], 0.)
        np.testing.assert_allclose(pure[1], pose(0., -.08))
        straight, _ = CameraPath(turn=0.).cameras(.5, 5.)
        np.testing.assert_array_equal(straight[2, :, :3], np.eye(3))
        with self.assertRaises(ValueError):
            CameraPath(focus=4., turn=.1).cameras(.5, 5.)

    def test_design(self):
        self.assertEqual(len(CHANGED), 6)
        for pool in PATHS:
            roles = [v.role for v in views(pool)]
            self.assertEqual(roles, ["train"]*32 + ["evaluate"]*16)
            sources = [relation(pool, s) for s in PATHS]
            self.assertEqual([sources.count(k) for k in ("own", "matched", "opposite", "orthogonal")],
                             [1, 1, 2, 4])


class CalibrationTests(unittest.TestCase):
    def test_sign_and_camera_inversion(self):
        track = np.array([[0, 1, 0, 0, 0, 0, 1, 1],
                          [.01, 3, 0, 0, 0, 0, -1, -1]])
        camera = camera_at(track, .005)
        np.testing.assert_allclose(camera @ [3., 0., 0., 1.], [0., -1., 0.], atol=1e-12)
        with self.assertRaises(ValueError):
            camera_at(track, .012)
        track[1, 0] = .03
        with self.assertRaises(ValueError):
            camera_at(track, .005)

    def test_windows_disjoint(self):
        self.assertEqual(len({i for window in WINDOWS for i in window}), 32)
        self.assertLess(max(max(w) for w in WINDOWS), 98)


@unittest.skipUnless(all(importlib.util.find_spec(name)
                         for name in ("torch", "vggt_omega")), "requires VGGT-Ω environment")
class ReplayTests(unittest.TestCase):
    def test_roles_and_leakage(self):
        import torch
        from omega_pilot.motion_run import train_only

        data = dict(weights=torch.zeros(1), features=torch.arange(48), target=torch.arange(48))
        train = train_only(data)
        for key in ("features", "target"):
            self.assertEqual(train[key].tolist(), list(range(32)))

    def test_equal_source_weighting(self):
        from omega_pilot.motion_run import metrics

        scores = {s: [0., 1.] if relation(10, s) == "opposite" else [1., 0.] for s in PATHS}
        result = metrics(10, scores, [1., 4.])
        self.assertEqual(result["regret"]["mismatched"], 1.)
        self.assertEqual(result["regret"]["matched"], 0.)
        self.assertEqual(result["regret"]["random"], 1.5)

    def test_cosine_correction(self):
        import torch
        from omega_pilot.motion_run import geometry

        g = {p: torch.tensor(path.direction, dtype=torch.float32) for p, path in PATHS.items()}
        fixed = dict.fromkeys(g, g[10])
        self.assertAlmostEqual(geometry(dict(fixed=fixed, varied=g))["contrast"], 4/3)
        self.assertEqual(geometry(dict(fixed=g, varied=g))["contrast"], 0.)

    def test_preserve_scene(self):
        from dataclasses import asdict
        from omega_pilot.motion_run import audit

        old = [dict(asdict(v), anchor="a", focal=412., rgb="b") for v in views(12)]
        new = [dict(v, direction=(-1, 0), rgb="c") for v in old]
        audit(12, old, new)
        new[-1]["anchor"] = "d"
        with self.assertRaises(ValueError):
            audit(12, old, new)

    def test_evaluation_swap(self):
        from omega_pilot.motion_crossover import compare, partner

        for p in CHANGED:
            self.assertNotEqual(p, partner(p))
            self.assertEqual(partner(partner(p)), p)
        result = compare({"fixed": [2., 1.], "varied": [1., 2.]},
                         {"fixed": [0., 3.], "varied": [2., 0.]})
        self.assertEqual(result["fixed_gain"], 3.)
        self.assertEqual(result["varied_gain"], 2.)
