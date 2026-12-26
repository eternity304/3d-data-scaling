import json
import unittest
from datetime import datetime

import numpy as np

from omega_pilot.drone_data import RELEASE, ROLES, SITES
from omega_pilot.drone_prepare import MANIFEST, rotation


class DroneSplitTests(unittest.TestCase):
    def test_capture_and_split(self):
        seen = set()
        data = json.loads(MANIFEST.read_text())
        self.assertEqual(set(data), set(ROLES))
        for site, (role, n) in ROLES.items():
            info = data[site]
            self.assertEqual((info["repo"], info["revision"], info["flight"]), SITES[site])
            self.assertGreater(info["flight"], RELEASE)
            self.assertEqual(len(info["files"]), n*4)
            self.assertEqual(len(info["blocks"]), n)
            self.assertEqual(sum(b["group"] for b in info["blocks"]), n//2)
            for b in info["blocks"]:
                self.assertEqual(b["role"], role)
                self.assertEqual(len(b["names"]), 4)
                self.assertTrue(5 <= b["span"] < 35 if b["group"] else 0 <= b["span"] < 3)
                for name in b["names"]:
                    file = info["files"][name]
                    stamp = datetime.strptime(file["captured"], "%Y:%m:%d %H:%M:%S")
                    self.assertEqual(stamp.strftime("%Y%m%d"), info["flight"])
                    self.assertTrue(name.startswith("DJI_"+info["flight"]))
                    self.assertNotIn(file["sha256"], seen)
                    seen.add(file["sha256"])

    def test_colmap_scalar_first(self):
        q = np.array([1., 0, 0, 1])/np.sqrt(2.)
        np.testing.assert_allclose(rotation(q) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(rotation(q), rotation(-q))
