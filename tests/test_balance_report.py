import unittest

import numpy as np

from omega_pilot.balance_report import CHECKS, EVAL, KEYS, SEEDS, metrics, report


class BalanceReportTests(unittest.TestCase):
    def test_zero_reverse_and_rotation_failure(self):
        truth = np.tile(np.eye(3), (4, 1, 1))
        estimate = truth.copy()
        estimate[3] = np.diag([-1., 1., -1.])
        target = np.tile([1., 0., 0.], (4, 1))
        prediction = target*np.array([1., -1., 0., 1.])[:, None]
        x = metrics(estimate, prediction, truth, target)
        self.assertEqual(x["joint"].tolist(), [True, False, False, False])
        self.assertEqual(x["undefined"].sum(), 1)
        self.assertEqual(x["rotation"].sum(), 3)
        self.assertEqual(x["direction"].sum(), 2)

    def test_gate_uses_every_seed_and_camera_controls(self):
        x = np.zeros((len(SEEDS), 2, len(CHECKS)+1, len(EVAL), len(KEYS)))
        rates = np.ones(len(SEEDS))*.1
        x[:, :, -2, :, KEYS.index("stationary")] = 3.
        x[:, :, -1, :, KEYS.index("angle")] = 1.
        x[:, 1, -2, :, KEYS.index("joint")] = .25
        result = report(x, rates)
        self.assertTrue(result["promote"])
        self.assertAlmostEqual(result["paired"]["joint"]["mean"], .25)
        x[0, 1, -1, :, KEYS.index("angle")] = 0.
        self.assertFalse(report(x, rates)["promote"])
        x[0, 1, -1, :, KEYS.index("angle")] = 1.
        x[1, 1, -2, :, KEYS.index("joint")] = 0.
        self.assertFalse(report(x, rates)["promote"])
        x[0, 0, 0, 0, 0] = 1.
        with self.assertRaises(AssertionError):
            report(x, rates)
