"""Analytic checks for the exact sign diagnostic."""

import unittest

from scripts.sign_power import SignTest


class SignPowerTests(unittest.TestCase):
    def test_eight_pairs_require_unanimity(self) -> None:
        test = SignTest.design(8)
        self.assertEqual(test.minimum_wins, 8)
        self.assertEqual(test.rejection_probability(0.5), 2 / 256)
        self.assertAlmostEqual(test.rejection_probability(0.75), 0.75**8 + 0.25**8)

    def test_empty_rejection_region(self) -> None:
        self.assertEqual(SignTest.design(5).rejection_probability(1.0), 0)

    def test_symmetric_and_conservative(self) -> None:
        for pairs in range(1, 65):
            test = SignTest.design(pairs)
            self.assertLessEqual(test.rejection_probability(0.5), 0.05)
            self.assertAlmostEqual(
                test.rejection_probability(0.7), test.rejection_probability(0.3)
            )

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            SignTest.design(0)
        with self.assertRaises(ValueError):
            SignTest.design(8, alpha=1)
        with self.assertRaises(ValueError):
            SignTest.design(8).rejection_probability(-0.1)
