import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.eth3d_benchmark import FRAME_HASH, REFERENCE, ordered_names
from omega_pilot.selection import SEEDS, balanced, batches, policies
from omega_pilot.specificity import METHODS

ROOT = Path(__file__).resolve().parents[1] / "research"


class PanelTests(unittest.TestCase):
    def test_intersection_before_index(self):
        names = ["x/C.JPG", "x/A.JPG", "x/B.JPG"]
        distorted = {"dslr_images/C.JPG": {}, "dslr_images/B.JPG": {}}
        self.assertEqual(ordered_names(distorted, names, [1, 0]), [names[0], names[2]])
        with self.assertRaises(ValueError):
            ordered_names(distorted, names, [2])

    def test_actual_manifest(self):
        panel = json.loads((ROOT/"eth3d-panel.json").read_text())
        self.assertEqual(panel["frame_hash"], FRAME_HASH)
        self.assertEqual(len(panel["scenes"]), 13)
        self.assertEqual(REFERENCE, ("courtyard", "office", "pipes"))
        self.assertEqual(len(set(panel["scenes"])-set(REFERENCE)), 10)
        rows = []
        for name, group in panel["scenes"].items():
            self.assertEqual(len(group), 10)
            self.assertIn(name, panel["targets"])
            self.assertEqual(len(set(r["index"] for r in group)), 10)
            rows.extend(group)
        self.assertEqual(len({r["sha256"] for r in rows}), 130)

    def test_selection_budget(self):
        choices = policies(ROOT/"specificity-28405", np.zeros(256))
        for name, ids in choices.items():
            np.testing.assert_array_equal(ids//2, np.arange(128))
            if name not in ("wide", "narrow"):
                np.testing.assert_array_equal((ids%2).reshape(8, 16).sum(1), np.full(8, 8))
        self.assertTrue(set(METHODS).issubset(choices))
        utility = np.zeros(256)
        utility[1::2] = np.arange(128)
        np.testing.assert_array_equal(balanced(utility)%2, np.tile(np.repeat([0, 1], 8), 8))

    def test_schedule(self):
        for seed in SEEDS:
            b = batches(seed)
            self.assertEqual(b.shape, (32, 32))
            for epoch in b.reshape(-1, 128):
                np.testing.assert_array_equal(np.sort(epoch), np.arange(128))
