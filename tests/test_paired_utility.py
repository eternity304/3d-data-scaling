import json
import unittest
from pathlib import Path

import numpy as np

from archive_checks import assert_replay
from omega_pilot.paired_utility import effects, paired_summary, report


class PairedUtilityTests(unittest.TestCase):
    def test_signed_changes_and_motion_order(self):
        base = np.ones((2, 2))
        changed = np.array([[.5, .5], [.75, 1.]])
        result = effects(base, changed)
        np.testing.assert_array_equal(result["benefit_lost"], [0, -.25])
        np.testing.assert_array_equal(result["reinforcing_minus_opposing"], [.25])
        np.testing.assert_array_equal(result["intact_change"], [-.5, -.25])

    def test_misleading_gain_and_missing_pair(self):
        data = np.ones((2, 2, 4))
        data[0, 1] += .25
        states = [dict(family=k, seed=1) for k in ("b", "a")]
        result = paired_summary(data, states, "a", "b")
        self.assertEqual(result["mean"]["intact_change"], 0.)
        self.assertEqual(result["mean"]["benefit_lost"], -.25)
        states[0]["seed"] = 2
        with self.assertRaises(ValueError):
            paired_summary(data, states, "a", "b")
        with self.assertRaises(ValueError):
            effects(np.ones((4, 2)), np.ones((1, 4, 2)))

    def test_archived_runs(self):
        root = Path(__file__).resolve().parents[1]/"research"
        saved = json.loads((root/"paired-utility.json").read_text())
        assert_replay(self, report(root), saved)
