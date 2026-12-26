import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.eth3d_benchmark import REFERENCE, digest
from omega_pilot.selection import SEEDS, batches, policies

ROOT = Path(__file__).resolve().parents[1] / "research"
ARCHIVE = ROOT / "eth3d-28417"


class RealPanelTests(unittest.TestCase):
    def test_reference_only(self):
        audit = json.loads((ARCHIVE / "audit.json").read_text())
        self.assertEqual(set(audit["targets"]), set(REFERENCE))
        self.assertEqual(set(audit["max_matrix_error"]), set(REFERENCE))
        self.assertLess(max(audit["max_matrix_error"].values()), 1e-5)
        self.assertEqual(audit["scores"], digest(ARCHIVE / "metrics.npz"))
        self.assertEqual(audit["policies"], digest(ARCHIVE / "policies.json"))
        inventory = json.loads((ROOT / "eth3d-panel.json").read_text())
        for name in REFERENCE:
            self.assertEqual(audit["targets"][name], inventory["targets"][name])
            self.assertEqual(audit["identity"][name]["atan2_identity"], 0.)

    def test_adaptation_direction_and_geometry_control(self):
        record = json.loads((ARCHIVE / "transfer.json").read_text())
        with np.load(ARCHIVE/"metrics.npz") as data:
            for col, key in ((0, "official"), (4, "so3")):
                changes = data["values"][..., col] - data["frozen"][:, None, None, col]
                self.assertEqual(int((changes > 0).sum()), record[key]["higher"])
                self.assertAlmostEqual(float(changes.min()), record[key]["minimum_increase"])
        plan = json.loads((ARCHIVE/"policies.json").read_text())
        keep = np.array(plan["choices"]["geometry"])
        np.testing.assert_array_equal(keep//2, np.arange(128))
        np.testing.assert_array_equal((keep%2).reshape(8, 16).sum(1), np.full(8, 8))

    def test_choices_from_development_data(self):
        plan = json.loads((ARCHIVE / "policies.json").read_text())
        choices = policies(ROOT/"specificity-28405", np.zeros(256))
        for method, ids in choices.items():
            if method != "geometry":
                np.testing.assert_array_equal(plan["choices"][method], ids)
        for seed in SEEDS:
            np.testing.assert_array_equal(plan["schedule"][str(seed)], batches(seed))

    def test_scene_and_schedule_averages(self):
        summary = json.loads((ARCHIVE / "summary.json").read_text())
        with np.load(ARCHIVE / "metrics.npz") as data:
            np.testing.assert_array_equal(data["scenes"], REFERENCE)
            names = data["policies"].tolist()
            self.assertEqual(data["values"].shape, (3, 16, 46, 5))
            controls = [i for i, name in enumerate(names) if name.startswith("random_")]
            self.assertEqual(len(controls), 32)
            for i, scene in enumerate(REFERENCE):
                for j, col in enumerate(data["columns"].tolist()):
                    self.assertAlmostEqual(data["frozen"][i, j], summary["frozen"]["scenes"][scene][col])
                    observed = data["values"][i, :, :, j]
                    self.assertAlmostEqual(observed[:, controls].mean(), summary["random"]["scenes"][scene][col])
                    for method in ("cosine", "geometry", "activation", "trajectory", "astra"):
                        self.assertAlmostEqual(observed[:, names.index(method)].mean(),
                                               summary[method]["scenes"][scene][col])
            for method in ("cosine", "geometry", "activation", "trajectory", "astra"):
                expected = summary["random"]["mean"]["rotation"] - summary[method]["mean"]["rotation"]
                self.assertAlmostEqual(summary[method]["advantage"]["random"]["mean"], expected)
