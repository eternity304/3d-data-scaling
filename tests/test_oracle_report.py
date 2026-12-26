import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.oracle_plot import plot
from omega_pilot.oracle_report import report, table


class OracleReportTests(unittest.TestCase):
    def test_missing_direction_and_failure(self):
        rows = np.zeros((3, 8))
        rows[:, :3] = [[1, 2, 15], [1, 0, np.nan], [0, np.nan, np.nan]]
        rows[:, 4] = [1, 0.5, np.nan]
        stats, passed = table(rows, True)
        self.assertEqual(stats["solver_failures"], 1)
        self.assertEqual(stats["undefined"], 1)
        self.assertEqual(stats["failed"], 2)
        self.assertEqual(stats["rotation"], 1)
        self.assertEqual(stats["depth10"], .5)
        self.assertEqual(passed.tolist(), [True, False, False])
        self.assertEqual(table(rows, False)[1].tolist(), [True, True, False])

    def test_reproduce_archives_and_figure(self):
        root = Path(__file__).resolve().parents[1]/"research"
        results = []
        for name in ("oracle-28524", "oracle-grid-28528"):
            results.append(report(root/name))
            self.assertEqual(results[-1], json.loads((root/name/"summary.json").read_text()))
        self.assertEqual(plot(*results)+"\n", (root/"oracle-precision.svg").read_text())
