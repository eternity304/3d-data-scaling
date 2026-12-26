import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from omega_pilot.stage1_plot import plot
from omega_pilot.stage1_report import (SHAPE, consistency, direction, gate, report, resample,
                                       summarize, visibility_mask)


class FrozenSummaryTests(unittest.TestCase):
    def test_archive_replay(self):
        folder = Path(__file__).resolve().parents[1]/"research/stage1-28470"
        saved = json.loads((folder/"summary.json").read_text())
        result = report(folder)
        self.assertEqual(saved["passed"], result["passed"])
        self.assertEqual(len(result["models"]), 24)
        for original, replay in zip(saved["models"], result["models"], strict=True):
            for key, value in original.items():
                if isinstance(value, dict):
                    for k, v in value.items():
                        self.assertAlmostEqual(replay[key][k], v, places=7)
                else:
                    self.assertEqual(replay[key], value)
        self.assertEqual(plot(saved), (folder/"curves.svg").read_text().strip())
        ElementTree.fromstring(plot(saved))

    def test_controls(self):
        truth = np.array([[-.16, .16], [-.72, .72]])
        for scale, order in ((1, 1), (.01, 1), (0, .5), (-1, 0)):
            values = direction(scale*truth, truth, 1)
            np.testing.assert_allclose(values["gain"], scale)
            np.testing.assert_allclose(values["order"], order)
        with self.assertRaises(ValueError):
            direction(truth, -truth, 1)

    def test_keep_scene_and_axis_together(self):
        axis = np.arange(32) % 2
        draws = resample(axis, 100)
        np.testing.assert_array_equal(axis[draws].sum(1), 16)
        self.assertEqual(summarize(np.tile(axis[:, None], (1, 32)), draws)["low"], .5)
        self.assertEqual(consistency(np.ones((32, 2)), axis), 1.)
        self.assertEqual(consistency(np.zeros((32, 2)), axis), .5)

    def test_visibility_ranking(self):
        v = np.repeat(np.arange(np.prod(SHAPE)//2), 2).reshape(SHAPE)
        high = visibility_mask(v)
        np.testing.assert_array_equal(high[..., 0], high[..., 1])
        np.testing.assert_equal(high.mean((0, 3, 4, 5)), np.full((2, 2), .5))
        self.assertTrue(high[16:].all())

    def test_both_initializations_required(self):
        row = dict(mixed=True, step=1000, size=2000, angle_delta=dict(mean=-.01),
                   travel_order=dict(low=.51), turn_order=dict(low=.55))
        a, b = dict(row, seed=1), dict(row, seed=2)
        self.assertTrue(gate([a, b]))
        self.assertFalse(gate([a, dict(b, turn_order=dict(low=.5))]))
        self.assertFalse(gate([dict(a, angle_delta=dict(mean=0)), b]))
        with self.assertRaises(ValueError):
            gate([a, a])
