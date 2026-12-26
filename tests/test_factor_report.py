import unittest

import numpy as np

from omega_pilot.factor_panel import CONDITIONS, SEEDS, SIZE
from omega_pilot.factor_report import center_angles, recover_points, report
from omega_pilot.oracle_geometry import visible_pairs
from omega_pilot.scene import render


class FactorReportTests(unittest.TestCase):
    def test_depth_replay(self):
        scene = render(23, .16, SIZE)
        pairs = visible_pairs(scene, 2, 16)
        z = np.zeros(676)
        z[pairs.ids] = pairs.xyz[:, 2]
        replay = recover_points(z, scene.poses[2], scene.focal)
        np.testing.assert_allclose(replay.xyz, pairs.xyz)
        np.testing.assert_allclose(replay.support, pairs.support)

    def test_center_convention(self):
        from omega_pilot.scene import pose

        truth = np.stack([pose(0, 0), pose(.16, .145), pose(-.16, -.145)])
        alt = np.stack([pose(0, 0), pose(.16, -.145), pose(.16, -.145)])
        change = np.eye(4)
        change[:3] = pose(.3, .5)
        np.testing.assert_allclose(center_angles(alt @ change, truth), [0, 180], atol=1e-5)

    def test_factor_isolation(self):
        shape = (len(SEEDS), len(CONDITIONS), 2)
        scores = np.ones((*shape, 3, 8))
        b, m, s, f = np.asarray(CONDITIONS).T
        scores[..., 0] = (b+2*m+.5*s+f)[None, :, None, None]
        scores[:, :, 1, :, 0] += 2
        scores[:, b == 0, :, :, 1] = np.nan
        lenses = np.ones((*shape, 4, 2))*SIZE*f[None, :, None, None, None]
        result = report(scores, lenses)
        groups = result["intact"]["groups"]
        self.assertEqual(groups["all"]["n"], 1152)
        self.assertEqual(groups["moving"]["direction_pass"], 768)
        self.assertAlmostEqual(groups["all"]["focal_mape"], 0)
        self.assertAlmostEqual(result["rotation_swap_minus_intact"]["mean"], 2)
        for name, effect in dict(sign=1., magnitude=.22, lens=.35, baseline=.56).items():
            stats = result["intact"]["contrasts"][name]["rotation"]
            for key in ("mean", "low", "high"):
                self.assertAlmostEqual(stats[key], effect)
