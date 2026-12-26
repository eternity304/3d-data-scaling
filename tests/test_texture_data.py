import unittest

import numpy as np

from omega_pilot.fit_data import MOTIONS
from omega_pilot.texture_data import (AXES, BANKS, BATCH, NOVEL, SEEDS, STEPS, TEXTURES, TRAIN,
                                      render_block, schedule, verify)


class TextureTests(unittest.TestCase):
    def test_equal_exposures(self):
        for seed in SEEDS:
            plan = schedule(seed)
            fixed, diverse = plan["fixed"], plan["diverse"]
            np.testing.assert_array_equal(fixed//TEXTURES, diverse//TEXTURES)
            np.testing.assert_array_equal(fixed[:len(TRAIN)], diverse[:len(TRAIN)])
            for p in plan.values():
                visits = np.sort((p//TEXTURES).reshape(-1, len(TRAIN)), axis=1)
                self.assertTrue((visits == np.arange(len(TRAIN))).all())
                self.assertEqual(len(p), STEPS)
            self.assertEqual(len(set(fixed)), len(TRAIN))
            n = len(BANKS["train"])
            self.assertTrue((np.sort(diverse.reshape(-1, n), axis=1) == np.arange(n)).all())
            np.testing.assert_array_equal(schedule(seed)["diverse"], diverse)

    def test_disjoint(self):
        self.assertFalse(set(TRAIN) & set(NOVEL))
        ids = [t for blocks in BANKS.values() for _, t in blocks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & (set(TRAIN) | set(NOVEL)))

    def test_surface_intervention(self):
        first, second = [render_block(BANKS[k][0]) for k in ("train", "fresh")]
        for k in set(first) - {"texture", "rgb"}:
            np.testing.assert_array_equal(first[k], second[k])
        self.assertEqual(len(first["rgb"]), BATCH)
        self.assertTrue((first["rgb"][:, 0] == first["rgb"][0, 0]).all())
        self.assertTrue((first["rgb"] != second["rgb"]).any(axis=(2, 3, 4)).all())
        np.testing.assert_array_equal(first["axis"], np.repeat(AXES, len(MOTIONS), axis=0))
        specs = BANKS["train"]
        rows = {k: np.concatenate([v]*len(specs)) for k, v in first.items() if k != "rgb"}
        rows["seed"], rows["texture"] = np.repeat(specs, BATCH, axis=0).T
        verify(rows, "train")
        rows["depth"][BATCH] += 1
        with self.assertRaises(AssertionError):
            verify(rows, "train")
