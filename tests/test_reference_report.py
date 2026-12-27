import json
import unittest
from pathlib import Path

import numpy as np

from archive_checks import assert_replay
from omega_pilot.drone_data import sha
from omega_pilot.reference_plot import plot
from omega_pilot.reference_report import compare, report
from omega_pilot.support_panel import CONTROLS, LAYOUTS, WIDTH


class ReferenceTests(unittest.TestCase):
    def test_focal_sensitivity_does_not_decide(self):
        n = len(LAYOUTS)*WIDTH
        truth = np.ones((n, 64))
        pred = np.ones((1, len(CONTROLS), n, 66))
        pred[..., :32] = .8
        pred[:, 0, :, :32] = .99
        pred[:, 0, :, -2:] = .5
        result = compare(pred, truth, ["release"], np.arange(len(LAYOUTS))[None])
        self.assertFalse(result["passed"])
        self.assertTrue(result["true_focal_passed"])
        self.assertLess(result["paired"]["repeat"]["gain"], 0)

    def test_replay(self):
        root = Path(__file__).resolve().parents[1]/"research"/"reference-29654"
        for name, digest in (("panel.json", "a1fbc53db7044acbb089dbbe0d80f4e7adb4d1287b0af98c54f1fbec336f4c2a"),
                             ("proxy.npz", "b11ec305e45f81befcf27081d5761c4445b5ac177256ae87ff6b17857ef32e9d"),
                             ("frozen.npz", "14440a87c94383c8240182ef7478ff62004f0ebf8febb75b28e8e6017e8d49c6")):
            self.assertEqual(sha(root/name), digest)
        saved = json.loads((root/"report.json").read_text())
        assert_replay(self, report(root), saved)
        self.assertEqual(plot(saved), (root/"reference.svg").read_text())
