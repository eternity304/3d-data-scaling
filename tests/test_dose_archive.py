import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.dose_analysis import read, summarize

ROOT = Path(__file__).resolve().parents[1] / "research"
OUT = ROOT/"dose-28430"


class DoseArchiveTests(unittest.TestCase):
    def test_endpoint_and_scene_identity(self):
        design, curves = read(OUT)
        self.assertEqual(curves["steps_0"].shape, (16, 6, 46, 5))
        self.assertLess(design["finite_error"], 2e-7)
        with np.load(ROOT/"eth3d-28417/metrics.npz") as old:
            np.testing.assert_allclose(curves["initial"][2:], old["initial"][:, 4], atol=1e-8)
            expected = old["values"][..., 4].transpose(1, 2, 0)
            np.testing.assert_allclose(curves["line"][:, -1, :, 2:], expected, atol=1e-8)

    def test_primary_summary(self):
        design, curves = read(OUT)
        report = json.loads((OUT/"summary.json").read_text())["random"]
        idx = [design["policies"].index(f"random_{i:02d}") for i in range(32)]
        for i, step in enumerate(design["steps"]):
            nonzero = curves["steps_1"][:, i][:, idx, 2:].mean(2)
            delta = nonzero-curves["initial"][2:].mean()
            stored = report["paths"]["0.01"][str(step)]
            self.assertAlmostEqual(float(delta.mean()), stored["mean"]["dslr_mean"])
            self.assertEqual(int((delta < 0).sum()), stored["smaller"]["dslr_mean"])
        self.assertEqual(summarize(OUT)["all"]["descent_derivative"]["n"], 46)
        self.assertEqual(report["final_derivative"]["n"], 512)
