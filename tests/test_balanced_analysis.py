import unittest

from omega_pilot.balanced_analysis import decision


class DecisionTests(unittest.TestCase):
    def test_choice_and_tie(self):
        # First chooses the better second arm. Second misses by 4. Last ties.
        scores = [1, 2, 2, 1, 3, 3]
        errors = [5, 2, 8, 4, 4, 2]
        gap, correct, magnitude = decision(scores, errors)
        self.assertAlmostEqual(gap, 5/3)
        self.assertAlmostEqual(correct, 0.5)
        self.assertAlmostEqual(magnitude, 3)
        self.assertEqual(decision(scores, errors), decision(scores[::-1], errors[::-1]))

    def test_small_gap_keeps_continuous_cost(self):
        regret, accuracy, _ = decision([1, 2], [0, 1e-7])
        self.assertEqual(accuracy, 0.5)
        self.assertEqual(regret, 1e-7)

    def test_invalid_records(self):
        for values in ([1], [], [1, float("nan")]):
            with self.assertRaises(ValueError):
                decision(values, values)
class ArchiveTests(unittest.TestCase):
    def test_summary_and_cross_checks(self):
        import json
        from pathlib import Path
        from omega_pilot.balanced_analysis import summarize

        root = Path(__file__).resolve().parents[1] / "research" / "balanced-28355"
        report = summarize(root)
        stored = json.loads((root / "summary.json").read_text())
        for method, results in report.items():
            for endpoint, result in results.items():
                for rule, values in result["rules"].items():
                    for metric in ("regret", "hit_rate"):
                        self.assertAlmostEqual(
                            values[metric], stored[method][endpoint]["rules"][rule][metric]
                        )
        checks = json.loads((root / "sensitivity.json").read_text())
        self.assertAlmostEqual(checks["means"]["own"],
                               report["adamw"]["dev_4"]["rules"]["matched"]["regret"])

    def test_matching_same_views_is_a_post_hoc_observation(self):
        import json
        from pathlib import Path
        from statistics import mean

        root = Path(__file__).resolve().parents[1] / "research" / "balanced-28355"
        cross = json.loads((root / "query-views.json").read_text())
        for label in ("narrow", "wide"):
            group = [r for r in cross["records"] if r["development"] == label]
            self.assertEqual(len(group), 8)
            for key in ("same", "opposite", "mixed"):
                self.assertAlmostEqual(mean(r[key] for r in group), cross["summary"][label][key])
