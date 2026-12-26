import importlib.util
import unittest

import numpy as np
import torch

from omega_pilot.oracle_geometry import (degrees, direction_error, essential, pnp, quantize,
                                         reconstruction, visible_pairs, wahba)
from omega_pilot.oracle_grid import aligned, centered
from omega_pilot.oracle_run import compare, matches, views
from omega_pilot.patch_geometry import XY, labels
from omega_pilot.pretrain_model import SmallGeometry


class OracleTests(unittest.TestCase):
    def test_visibility_and_quantization(self):
        v = views(829001, .72, -.145)
        for j, row in enumerate(labels(v, np.arange(4)), 1):
            pairs = visible_pairs(v, j, 8)
            np.testing.assert_array_equal(pairs.ids, np.flatnonzero(row[:, 0] >= 0))
            xy = XY[row[pairs.ids, 0].astype(int)]*8+4.5-32
            np.testing.assert_array_equal(quantize(pairs.support, 8, 64), xy)
            np.testing.assert_array_equal(quantize(pairs.anchor, 8, 64), pairs.anchor)

    def test_grid_phase(self):
        p = visible_pairs(views(829001, 0., 0.), 1, 8)
        for cell in (1, 2, 4, 8):
            np.testing.assert_allclose(aligned(p, cell), p.anchor)
        query, xy = centered(p)
        np.testing.assert_allclose(query.anchor, xy)
        np.testing.assert_allclose(query.xyz[:, :2]*query.focal/query.xyz[:, 2:], xy)
        self.assertGreater(np.linalg.norm(quantize(p.support, 4, 64)-p.anchor), 0)

    def test_zero_translation(self):
        v = views(829000, 0., .145)
        p = visible_pairs(v, 1, 8)
        estimate = wahba(p, p.support)
        self.assertLess(degrees(estimate.rotation @ v.poses[1, :, :3].T), 1e-7)
        self.assertTrue(np.isnan(direction_error(estimate.translation, np.ones(3))))
        self.assertIsNone(wahba(p, p.support[:2]))

    @unittest.skipUnless(importlib.util.find_spec("cv2"), "load opencv/4.10.0 for solver tests")
    def test_exact_and_quantized_recovery(self):
        torch.set_num_threads(1)
        v = views(829001, .5, .12)
        p = visible_pairs(v, 1, 8)
        for estimate in (pnp(p, p.support), essential(p, p.support, 0)):
            self.assertLess(degrees(estimate.rotation @ v.poses[1, :, :3].T), 1e-5)
            self.assertLess(direction_error(estimate.translation, v.poses[1, :, 3]), 1e-5)
            self.assertEqual(reconstruction(p, p.support, estimate, .5), (1., 1.))
        self.assertIsNone(essential(p, p.anchor, 8))
        model = SmallGeometry(width=16, heads=2).eval()
        with torch.inference_mode():
            candidates = matches([v], {1: model})
            _, rows = compare(v, 1, [x[0, 0] for x in candidates.values()], 8)
        self.assertEqual(len(rows), 13)
        self.assertTrue(all(len(row) == 8 for row in rows))
        self.assertEqual(rows[8][-2], 1.)
