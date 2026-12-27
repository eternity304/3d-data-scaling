"""Render the support panel at native resolution and check the input pairing."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .drone_data import sha
from .omega_diagnostic import CHECKPOINT, SIDE, WEIGHTS_SHA
from .pretrain_data import SCALE
from .scene import CameraPath, render
from .support_panel import CONTROLS, LAYOUTS, WIDTH, panel
from .transfer_design import STRATA


def native(layout: int):
    result = []
    for axis, b, travel in STRATA:
        for arm in (-1, 1):
            v = render(layout, b*travel, SIDE, focal_ratio=1.,
                       path=CameraPath(((1, 0), (0, 1))[axis], turn=.145*arm*travel))
            result.append(v)
    return result


def prepare(dest: Path, checkpoint: Path):
    torch.set_num_threads(1)
    if checkpoint.name != CHECKPOINT or sha(checkpoint) != WEIGHTS_SHA:
        raise ValueError("wrong reference weights")
    images, target = panel()
    np.save(dest/"low.npy", (images.numpy()*255).round().astype(np.uint8))
    np.save(dest/"truth.npy", target.depth[:, 0].flatten(1).numpy())
    for i, layout in enumerate(LAYOUTS):
        clips = native(layout)
        bank = np.stack([np.rint(v.rgb*255).astype(np.uint8) for v in clips])
        if not (bank[:, 0] == bank[0, 0]).all() or not all(v.focal == SIDE for v in clips):
            raise ValueError("anchor or calibration drift")
        poses = np.stack([v.poses for v in clips])
        segment = slice(i*WIDTH, (i+1)*WIDTH)
        np.testing.assert_allclose(poses[..., :3], target.rotation[segment].numpy(), atol=1e-6)
        np.testing.assert_allclose(poses[..., 3]/SCALE, target.translation[segment].numpy(), atol=1e-6)
        np.save(dest/f"{layout}.npy", bank)
        print(layout, flush=True)
    hashes = {p.name: sha(p) for p in sorted(dest.glob("*.npy"))}
    meta = dict(layouts=LAYOUTS, controls=CONTROLS, checkpoint=WEIGHTS_SHA,
                files=hashes, side=SIDE, numpy=np.__version__)
    (dest/"panel.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
