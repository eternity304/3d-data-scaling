import json
import unittest
from pathlib import Path

import numpy as np

from omega_pilot.balance_plot import plot
from omega_pilot.balance_report import report
from tests.archive_checks import assert_replay


class BalanceArchiveTests(unittest.TestCase):
    def test_trillium_replay(self):
        folder = Path(__file__).resolve().parents[1]/"research"/"balance-1656048"
        with np.load(folder/"layouts.npz") as z:
            result = report(z["panel"], z["rates"])
        saved = json.loads((folder/"summary.json").read_text())
        assert_replay(self, result, saved)
        self.assertEqual(plot(saved)+"\n", (folder/"balance.svg").read_text())
        for arm in result["arms"]:
            self.assertEqual(len(arm["history"]), len(result["checks"]))
            self.assertEqual(arm["history"][-1], arm["final"])
            self.assertLessEqual(arm["final"]["joint"], arm["final"]["direction"])
