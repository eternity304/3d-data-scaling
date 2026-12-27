import unittest

import numpy as np

from omega_pilot.proxy_labels import targets
from omega_pilot.scene import CameraPath, SceneViews, pose, render


def plane(shift: float) -> SceneViews:
    # At z=4, f=128, moving the camera left by shift/32 shifts pixels right.
    cameras = np.stack([pose(0, 0), pose(-shift/32, 0), pose(0, 0)])
    depth = np.full((3, 128, 128), 4., dtype=np.float32)
    return SceneViews(np.zeros((3, 3, 128, 128), np.float32), depth, cameras, 128.)


class ProxyLabelTests(unittest.TestCase):
    def test_translation_and_support_order(self):
        out = targets(plane(8), np.array([0, 2, 1]))
        cells = np.arange(256).reshape(16, 16)
        np.testing.assert_array_equal(out.match[0], cells.ravel())
        expected = cells+1
        expected[:, -1] = -1
        np.testing.assert_array_equal(out.match[1], expected.ravel())
        np.testing.assert_array_equal(out.same_cell[1], (expected.ravel() >= 0)*64)
        with self.assertRaises(ValueError):
            targets(plane(0), np.array([1, 0, 2]))

    def test_pixel_center_and_occlusion(self):
        # The first center is at 4.5. Crossing 8.0 changes its target patch.
        self.assertEqual(targets(plane(3.49), np.arange(3)).match[0, 0], 0)
        scene = plane(3.51)
        self.assertEqual(targets(scene, np.arange(3)).match[0, 0], 1)
        scene.depth[1, 4, 8] = 2
        occluded = targets(scene, np.arange(3))
        self.assertEqual(occluded.match[0, 0], -1)
        self.assertEqual(occluded.same_cell[0, 0], 0)
        self.assertEqual(occluded.match[1, 0], 0)

    def test_masked_native_renders(self):
        for layout, axis in ((882000, (1, 0)), (882001, (0, 1))):
            for arm in (-1, 1):
                scene = render(layout, .72, 128, focal_ratio=1., path=CameraPath(axis, turn=arm*.145))
                out = targets(scene, np.arange(4))
                np.testing.assert_array_equal(out.valid.sum((1, 2)), [255]*4)
                self.assertTrue(np.all(out.match[:, 0] == -1))
                self.assertTrue(np.all((out.match >= 0).sum(1) > 0))
                self.assertTrue(np.all(out.match < 256))
                np.testing.assert_allclose(out.depth[out.valid]*6, scene.depth[:, 4::8, 4::8][out.valid])
