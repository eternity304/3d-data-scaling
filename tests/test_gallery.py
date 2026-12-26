import unittest

import numpy as np

from omega_pilot.gallery import (HELD_OUT, PREVIEW, Condition, Solid, conditions,
                                 intersect, render)
from omega_pilot.scene import overlap, project


class GalleryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip = render(PREVIEW, Condition(.65, .65, True, False), 48)

    def test_independent_controls(self):
        self.assertNotIn(PREVIEW, HELD_OUT)
        self.assertEqual(len(set(conditions())), 16)
        base = self.clip
        for variant in conditions():
            sample = render(PREVIEW, variant, 48)
            self.assertTrue(np.isfinite(sample.views.rgb).all())
            self.assertTrue(np.all(sample.views.depth > 0))
            self.assertGreaterEqual(sample.instances.min(), 0)
            self.assertLess(sample.instances.max(), len(sample.names))
            if variant.screen and not variant.recolor:
                np.testing.assert_array_equal(sample.views.rgb[0], base.views.rgb[0])
            pose, ref = sample.views.poses, base.views.poses
            if variant.turn_scale == .65:
                np.testing.assert_allclose(pose[:, :, :3], ref[:, :, :3], atol=1e-12)
            center = -pose[:, :, :3].transpose(0, 2, 1) @ pose[:, :, 3:]
            np.testing.assert_allclose(center[:, 0, 0],
                                       variant.travel*np.array([0, -1, .55, 1.25]), atol=1e-12)
        self.assertTrue(0 < overlap(base.views) < 1)

    def test_geometry_and_appearance(self):
        alt = render(PREVIEW, Condition(.65, .65, True, True), 48)
        np.testing.assert_array_equal(alt.instances, self.clip.instances)
        np.testing.assert_array_equal(alt.views.depth, self.clip.views.depth)
        self.assertFalse(np.array_equal(alt.views.rgb, self.clip.views.rgb))
        clear = render(PREVIEW, Condition(.65, .65, False, False), 48)
        nearer = self.clip.views.depth < clear.views.depth
        self.assertTrue(nearer.any())
        screen = [i for i, v in enumerate(self.clip.names) if v.startswith("screen")]
        np.testing.assert_array_equal(nearer, np.isin(self.clip.instances, screen))
        np.testing.assert_array_less(self.clip.views.depth, clear.views.depth + 1e-4)

    def test_known_surfaces(self):
        ray = np.array([[[0., 0., 1.], [.5, 0., 1.]]], dtype=np.float32)
        for sphere in (True, False):
            obj = Solid("fixture", (0., 0., 5.), (1.,)*3, "ink", sphere=sphere)
            z, normals = intersect(obj, np.zeros(3, dtype=np.float32), ray)
            self.assertAlmostEqual(z[0, 0], 4.)
            self.assertTrue(np.isinf(z[0, 1]))
            np.testing.assert_allclose(normals[0, 0], [0., 0., -1.])

    def test_parallax_and_camera_sign(self):
        from dataclasses import replace
        from omega_pilot.gallery_checks import visibility

        same_turn = render(PREVIEW, Condition(.10, .65, True, False), 48)
        actual = visibility(self.clip)
        self.assertGreater(actual["mean_median_parallax_deg"],
                           3 * visibility(same_turn)["mean_median_parallax_deg"])
        scene = self.clip.views
        poses = scene.poses.copy()
        poses[:, :, 3] *= -1
        wrong = replace(self.clip, views=replace(scene, poses=poses))
        self.assertLess(visibility(wrong)["mean_visible"], actual["mean_visible"])

    def test_camera_convention(self):
        scene = self.clip.views
        focal = scene.focal
        camera = scene.poses[1]
        y, x = np.indices((48, 48)) + .5 - 24
        z = scene.depth[1]
        local = np.stack((x*z/focal, y*z/focal, z), -1)
        world = (local - camera[:, 3]) @ camera[:, :3]
        back = project(world, camera, focal)
        np.testing.assert_allclose(back, np.stack((x, y, z), -1), atol=1e-5)
        floor = self.clip.instances[1] == self.clip.names.index("floor")
        self.assertTrue(floor.any())
        np.testing.assert_allclose(world[floor, 1], 1.5, atol=2e-6)
