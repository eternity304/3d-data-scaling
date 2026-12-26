import json
import unittest
from pathlib import Path

import numpy as np

from archive_checks import assert_replay
from omega_pilot.fit_response import analyze, response
from omega_pilot.fit_plot import plot
from omega_pilot.fit_report import passed, report, score


class FitReportTests(unittest.TestCase):
    def test_decision(self):
        row = dict(joint=46, pairs=48, angle=1., stationary=7.)
        self.assertTrue(passed(row, dict(angle=5.)))
        self.assertFalse(passed(dict(row, joint=45), dict(angle=5.)))
        self.assertFalse(passed(dict(row, stationary=1.), dict(angle=5.)))
        self.assertFalse(passed(row, dict(angle=1.)))

    def test_support_only(self):
        r = np.tile(np.eye(3), (2, 4, 1, 1))
        t = np.ones((2, 4, 3))
        labels = dict(train_rotation=r, train_translation=t, train_arm=np.array([-1, 1]))
        pred = np.concatenate((r, t[..., None]), -1)
        pred[:, 0] = 0
        pred[0, 1, :, 3] *= -1
        pred[1, 2, :, 3] = 0
        result = score(pred, labels)
        self.assertEqual(result["joint"], 4)
        self.assertEqual(result["undefined"], 1)
        self.assertEqual(result["opposing"], 2)
        self.assertEqual(result["reinforcing"], 2)

    def test_paired_motion_projection(self):
        truth = np.arange(12).reshape(2, 3, 2)
        for scale, ordering in ((1., 1.), (.25, 1.), (0., .5), (-1., 0.)):
            result = response(truth*scale+5, truth, [1, 0])
            self.assertAlmostEqual(result["mean_gain"], scale)
            self.assertEqual(result["ordering"], ordering)
        with self.assertRaises(ValueError):
            response(truth, truth, [1, 0, 1])

    def test_archive(self):
        root = Path(__file__).resolve().parents[1]/"research"/"fit-1656254"
        saved = json.loads((root/"report.json").read_text())
        assert_replay(self, report(root), saved)
        assert_replay(self, analyze(root), json.loads((root/"response.json").read_text()))
        self.assertEqual(plot(saved), (root/"fit.svg").read_text())
