import json
import unittest
from pathlib import Path

from archive_checks import assert_replay
from omega_pilot.drone_data import sha
from omega_pilot.uco_report import report


class UcoArchiveTests(unittest.TestCase):
    def test_audit_replay(self):
        root = Path(__file__).resolve().parents[1]/"research/uco-29523"
        path = root/"audit.json"
        self.assertEqual(sha(path), "7cb6389708ab7fc98e466d3b787e4657020f2097d22dd775d40f1d9fbd178486")
        audit = json.loads(path.read_text())
        saved = json.loads((root/"summary.json").read_text())
        assert_replay(self, report(audit), saved)
        audit["scenes"][next(iter(audit["scenes"]))]["pairs"].pop()
        with self.assertRaises(ValueError):
            report(audit)
