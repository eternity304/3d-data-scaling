"""Render the support panel at native resolution and check the input pairing."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import detail_panel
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


def prepare(dest: Path, checkpoint: Path, *, detail: bool = False):
    torch.set_num_threads(1)
    if checkpoint.name != CHECKPOINT or sha(checkpoint) != WEIGHTS_SHA:
        raise ValueError("wrong reference weights")
    layouts = detail_panel.LAYOUTS if detail else LAYOUTS
    images, target = panel(layouts)
    # In the detail control, only the labels and poses from panel() are used.
    low = []
    np.save(dest/"truth.npy", target.depth[:, 0].flatten(1).numpy())
    for i, layout in enumerate(layouts):
        clips = native(layout)
        bank = np.stack([np.rint(v.rgb*255).astype(np.uint8) for v in clips])
        if not (bank[:, 0] == bank[0, 0]).all() or not all(v.focal == SIDE for v in clips):
            raise ValueError("anchor or calibration drift")
        if detail:
            low.append(detail_panel.downsample(bank))
        poses = np.stack([v.poses for v in clips])
        segment = slice(i*WIDTH, (i+1)*WIDTH)
        np.testing.assert_allclose(poses[..., :3], target.rotation[segment].numpy(), atol=1e-6)
        np.testing.assert_allclose(poses[..., 3]/SCALE, target.translation[segment].numpy(), atol=1e-6)
        np.save(dest/f"{layout}.npy", bank)
        print(layout, flush=True)
    rgb = np.concatenate(low) if detail else (images.numpy()*255).round().astype(np.uint8)
    np.save(dest/"low.npy", rgb)
    hashes = {p.name: sha(p) for p in sorted(dest.glob("*.npy"))}
    meta = dict(layouts=layouts, controls=CONTROLS, checkpoint=WEIGHTS_SHA,
                files=hashes, side=SIDE, numpy=np.__version__)
    if detail:
        meta.update(inputs=detail_panel.INPUTS, filter=detail_panel.FILTER,
                    low_side=detail_panel.LOW_SIDE, torch=torch.__version__)
    (dest/"panel.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    prepare(args.dest, args.checkpoint, detail=args.detail)
