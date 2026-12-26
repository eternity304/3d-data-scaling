import unittest

import numpy as np

from omega_pilot.pose_audit import orthogonal, rotation_error


class PoseAuditTests(unittest.TestCase):
    def test_rounded_rotation_is_not_a_change(self):
        target = np.tile(np.eye(4), (3, 1, 1))
        target[1, :3, :3] *= .999999
        self.assertAlmostEqual(float(rotation_error(target, target)), 0.)
        corrected = orthogonal(target)
        np.testing.assert_allclose(corrected[1], np.eye(4))
        self.assertNotEqual(target[1, 0, 0], 1.)

    def test_known_angle_and_joint_rotation(self):
        target = np.tile(np.eye(4), (2, 1, 1))
        rotated = target.copy()
        rotated[0, :2, :2] = [[0., -1.], [1., 0.]]
        joint = np.stack([rotated[0], rotated[0]])
        values = rotation_error(np.stack([target, rotated, joint]), target)
        np.testing.assert_allclose(values, [0., 90., 0.], atol=1e-12)

    def test_reflection_rejected(self):
        raw = np.eye(4)[None]
        raw[:, 1, 1] = -1
        with self.assertRaises(ValueError):
            orthogonal(raw)
