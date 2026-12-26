"""Audit archived removal outcomes independently of model and optimizer code."""

import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.tda_design import METHODS, REPEAT_SEEDS, order, removals

ROOT = Path(__file__).resolve().parents[1] / "research/tda"
REPORT = json.loads((ROOT / "report.json").read_text())


class ArchiveTests(unittest.TestCase):
    def test_exact_mask_and_order_reuse(self):
        first = json.loads((ROOT / "original/design.json").read_text())
        repeat = json.loads((ROOT / "repeat/orders.json").read_text())
        np.testing.assert_array_equal(first["removed"], removals())
        for s in (42, 43, *REPEAT_SEEDS):
            orders = first["orders"] if s in (42, 43) else repeat
            np.testing.assert_array_equal(orders[str(s)], order(s))

    def test_independent_rank_and_loss_checks(self):
        with np.load(ROOT / "original/scores.npz", allow_pickle=False) as f:
            scores = {k: f[k] for k in METHODS}
        top = json.loads((ROOT / "original/top.json").read_text())
        for k, score in scores.items():
            np.testing.assert_array_equal(np.argsort(-score, axis=0, kind="stable")[:3].T, top[k])
        for seed in (42, 43, *REPEAT_SEEDS):
            folder = "repeat" if seed in REPEAT_SEEDS else "original"
            saved = json.loads((ROOT / folder / f"seed-{seed}.json").read_text())
            summary = REPORT["repeat"] if folder == "repeat" else REPORT["first"]["seeds"]
            for k, score in scores.items():
                result = summary[str(seed)]["methods"][k]
                self.assertAlmostEqual(result["qld"]["qld"], np.mean(saved["targeted"][k]), places=14)
                x = score[removals()].sum(1)
                y = np.asarray(saved["bank"])
                # The local arrays are continuous. Guard the independent ordinal-rank formula.
                for arr in (x, y):
                    self.assertTrue((np.diff(np.sort(arr, axis=0), axis=0) > 0).all())
                a, b = (arr.argsort(0).argsort(0) for arr in (x, y))
                n = len(a)
                rho = 1 - 6*((a-b)**2).sum(0)/(n*(n**2-1))
                self.assertAlmostEqual(float(rho.mean()), result["lds"]["lds"], places=12)

    def test_repeat_excludes_estimation_order(self):
        self.assertFalse({42, 43}.intersection(REPEAT_SEEDS))
        rows = [json.loads((ROOT / "repeat" / f"seed-{s}.json").read_text()) for s in REPEAT_SEEDS]
        for method in METHODS:
            actual = np.mean([r["targeted"][method] for r in rows])
            reported = REPORT["average"]["methods"][method]["qld"]["qld"]
            self.assertAlmostEqual(float(actual), reported, places=14)
