import unittest

from omega_pilot.regime_analysis import cells, paired_summary


class RegimeAnalysisTests(unittest.TestCase):
    def test_paired_sign_test(self):
        wins = paired_summary([1.] * 8)
        self.assertEqual(wins["sign_p"], 2/256)
        self.assertEqual(wins["interval"], [1., 1.])
        ties = paired_summary([0., 0.])
        self.assertEqual(ties["sign_p"], 1)
        split = paired_summary([0., -1., 1., 1., 1.])
        self.assertEqual(split["sign_p"], 10/16)

    def test_correct_regime_for_each_decision(self):
        scores = {"narrow": [2, 1]*24, "wide": [1, 2]*24,
                  "mixed": [1, 1]*24, "train": [2, 1]*24}
        outcomes = {"angles": [[0, 2]*8, [3, 0]*8]*24}
        result = cells({"scores": scores}, outcomes)
        self.assertEqual(result["narrow"]["wide"]["regret"], 3)
        self.assertEqual(result["wide"]["narrow"]["regret"], 2)
        for row in result.values():
            self.assertEqual(row["match"]["regret"], 0)
            self.assertEqual(row["mixed"], row["random"])
        with self.assertRaises(ValueError):
            cells({"scores": scores}, {"angles": outcomes["angles"][:-1]})
