import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from omega_pilot import detail_panel as panel
from omega_pilot.drone_data import sha
from omega_pilot.omega_diagnostic import SIDE, WEIGHTS_SHA
from omega_pilot.reference_frozen import verify
from omega_pilot.support_panel import CONTROLS, LAYOUTS


class DetailPanelTests(unittest.TestCase):
    def test_filter_and_fixed_anchor(self):
        self.assertFalse(set(LAYOUTS).intersection(panel.LAYOUTS))
        rgb = np.zeros((2, 4, 3, SIDE, SIDE), dtype=np.uint8)
        rgb[:, 0] = 37
        rgb[:, 1, :, :, ::2] = 255
        rgb[1, 2] = 255
        low = panel.downsample(rgb)
        self.assertEqual(low.shape, (2, 4, 3, 64, 64))
        self.assertEqual(low.dtype, np.float32)
        np.testing.assert_allclose(low[:, 0], 37, atol=.0001)
        np.testing.assert_allclose(low[:, 1, :, 1:-1, 1:-1], 127.5, atol=1)
        self.assertGreater(float(low[1, 2].mean()), 254.99)
        self.assertEqual(float(low[0, 2].max()), 0.)
        rgb[1, 0] = 99
        with self.assertRaises(ValueError):
            panel.downsample(rgb)

    def test_manifest_rejects_mixed_pipelines_and_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {}
            for name in ["low", "truth", *panel.LAYOUTS]:
                path = root/f"{name}.npy"
                np.save(path, np.zeros(1))
                files[path.name] = sha(path)
            doc = dict(layouts=panel.LAYOUTS, controls=CONTROLS, checkpoint=WEIGHTS_SHA,
                       files=files, side=SIDE, inputs=panel.INPUTS, filter=panel.FILTER,
                       low_side=64)
            manifest = root/"panel.json"
            manifest.write_text(json.dumps(doc))
            digest = sha(manifest)
            verify(root, digest, detail=True)
            with self.assertRaises(ValueError):
                verify(root, digest)
            (root/"low.npy").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify(root, digest, detail=True)
