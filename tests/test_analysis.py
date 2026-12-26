import unittest

from omega_pilot.analyze import contrast, outcomes, spearman


class AnalysisTests(unittest.TestCase):
    def test_direction_and_symmetry(self):
        scores = [1, 3, 2, 1]
        self.assertEqual(contrast(scores, [0, 1]), 3)
        self.assertEqual(contrast(scores, [1, 0]), -3)
        with self.assertRaises(ValueError):
            contrast(scores, [1])

    def test_ties(self):
        self.assertEqual(outcomes([0, 1, -1, 1], [1, 1e-10, -1, -1], 1e-6),
                         {"hits": 1, "misses": 1, "ties": 2})
        self.assertIsNone(spearman([1, 1], [0, 1]))
        self.assertAlmostEqual(spearman([1, 1, 2], [2, 2, 1]), -1)
        self.assertAlmostEqual(spearman([1, 1, 2], [1, 2, 3]), 3**0.5 / 2)
