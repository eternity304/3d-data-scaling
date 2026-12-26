"""Independent reconstructions from archived matrices and intervention outcomes."""

import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.ensemble import METHODS
from omega_pilot.ensemble_analysis import read

ROOT = Path(__file__).resolve().parents[1] / "research"
OUT = ROOT / "ensemble-28398"


def ordinal_lds(x, y):
    # Strict ranks on the archived data allow a second Spearman formula.
    for v in (x, y):
        if (np.diff(np.sort(v, axis=0), axis=0) == 0).any():
            raise ValueError("unexpected tied ranks")
    d = x.argsort(0).argsort(0) - y.argsort(0).argsort(0)
    return float((1 - 6*(d**2).sum(0)/(len(x)*(len(x)**2-1))).mean())


class ArchivedEnsembleTests(unittest.TestCase):
    def test_integrity_and_prior_design(self):
        sums, banks, _, _ = read(OUT, ROOT / "tda")
        self.assertEqual(sums["cosine"].shape, banks.shape)
        checks = json.loads((OUT/"checks.json").read_text())
        self.assertEqual(len(checks), 16)
        self.assertLess(max(row["max_derivative_error"] for row in checks.values()), 1e-10)

    def test_aggregate_and_controls(self):
        summary = json.loads((OUT/"summary.json").read_text())
        masks = np.array(json.loads((OUT/"design.json").read_text())["removed"])
        with np.load(OUT/"scores.npz") as models, np.load(OUT/"outcomes.npz") as effects:
            target = effects["bank"].mean(0)
            for m in METHODS:
                raw = models[m]
                for n, row in summary["curves"][m].items():
                    blocks = np.split(raw, len(raw)//int(n))
                    predicted = [x.mean(0)[masks].sum(1) for x in blocks]
                    values = [ordinal_lds(x, target) for x in predicted]
                    np.testing.assert_allclose(row["blocks"], values, rtol=0, atol=1e-12)
                method = summary["methods"][m]
                wrong = np.roll(raw.mean(0), -1, 1)[masks].sum(1)
                self.assertAlmostEqual(ordinal_lds(wrong, target), method["wrong"]["lds"]["estimate"])
                self.assertAlmostEqual(effects[m].mean(), method["qld"]["estimate"], places=14)
                self.assertAlmostEqual((effects[m]-target.mean(0)).mean(),
                                       method["comparisons"]["random"]["qld"]["estimate"], places=14)
            self.assertAlmostEqual(ordinal_lds(effects["bank"][:8].mean(0), effects["bank"][8:].mean(0)),
                                   summary["evaluation_agreement"], places=12)

    def test_independent_top_overlap(self):
        summary = json.loads((OUT/"audit.json").read_text())
        with np.load(OUT/"scores.npz") as models:
            for m in METHODS:
                a, b = [x.mean(0).argsort(0)[-3:].T for x in np.split(models[m], 2)]
                common = (a[:, :, None] == b[:, None, :]).any(2)
                row = summary["methods"][m]["top_overlap"]
                self.assertEqual(int(common.sum()), row["shared"])
                self.assertEqual(int(common.all(1).sum()), row["identical"])

    def test_within_baseline_ranks(self):
        groups = json.loads((OUT/"geometry.json").read_text())
        ids = np.array(json.loads((OUT/"design.json").read_text())["removed"])
        counts = (ids % 2).sum(1)
        with np.load(OUT/"scores.npz") as models, np.load(OUT/"outcomes.npz") as effects:
            y = effects["bank"].mean(0)
            for method in METHODS:
                x = models[method].mean(0)[ids].sum(1)
                total = 0.
                for count in range(4):
                    selected = counts == count
                    rho = ordinal_lds(x[selected], y[selected])
                    self.assertAlmostEqual(rho, groups["by_count"][str(count)][method])
                    total += selected.mean()*rho
                self.assertAlmostEqual(total, groups["weighted"][method])
