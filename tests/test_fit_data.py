import unittest

import numpy as np
import torch

from omega_pilot.fit_data import MOTIONS, NOVEL, TRAIN, bank
from omega_pilot.pretrain import batch
from omega_pilot.pretrain_model import Geometry, camera_terms, metrics


class FitDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = bank(TRAIN)

    def test_crossed_motion(self):
        self.assertFalse(set(TRAIN) & set(NOVEL))
        self.assertEqual(len(set(MOTIONS)), 8)
        for s in TRAIN:
            rows = {k: v[self.rows["seed"] == s] for k, v in self.rows.items()}
            self.assertEqual(list(zip(rows["baseline"], rows["travel"], rows["arm"])), list(MOTIONS))
            self.assertTrue(np.all(rows["rgb"][:, 0] == rows["rgb"][0, 0]))
            self.assertEqual(len({v.tobytes() for v in rows["rgb"][:, 1:]}), len(MOTIONS))
            np.testing.assert_allclose(rows["rotation"][::2], rows["rotation"][1::2].swapaxes(-1, -2))
            centers = -np.einsum("bvji,bvj->bvi", rows["rotation"], rows["translation"])
            np.testing.assert_allclose(centers[::2], centers[1::2], atol=1e-7)
            np.testing.assert_allclose(centers[:, 3, s % 2],
                                       1.25*rows["baseline"]*rows["travel"]/6, atol=1e-7)

    def test_texture_only(self):
        other = bank(TRAIN, retexture=True)
        for k in set(other) - {"texture", "rgb"}:
            np.testing.assert_array_equal(self.rows[k], other[k])
        self.assertTrue((other["rgb"] != self.rows["rgb"]).any(axis=(2, 3, 4)).all())

    def test_supervision(self):
        _, target = batch({k: torch.as_tensor(v) for k, v in self.rows.items()}, slice(None))
        pred = Geometry(torch.eye(3).expand_as(target.rotation), torch.zeros_like(target.translation),
                        target.depth, target.focal)
        _, r, t = camera_terms(pred, target)
        torch.testing.assert_close(r, (pred.rotation-target.rotation)[:, 1:].square().mean((1, 2, 3)))
        torch.testing.assert_close(t, target.translation[:, 1:].square().mean((1, 2)))
        original = metrics(pred, target)
        torch.testing.assert_close(original["loss"], original["point"] + 10*r + 10*t)
