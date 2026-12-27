"""Frozen anchor reconstruction on matched clips. CPU only, without an optimizer."""

import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .pretrain import FIELDS
from .pretrain_model import Geometry, SmallGeometry
from .support_panel import CONTROLS, LAYOUTS, WIDTH, checkpoints, intervene, load_state, panel
from .transfer_design import STRATA


def errors(pred: Geometry, truth: Geometry) -> torch.Tensor:
    """Return anchor-only Euclidean, absolute log-depth and log-focal errors."""
    point = (pred.points()[:, 0]-truth.points()[:, 0]).norm(dim=-1).mean(1)
    depth = (pred.depth[:, 0].log()-truth.depth[:, 0].log()).abs().mean((1, 2))
    focal = (pred.focal.log()-truth.focal.log()).abs()
    return torch.stack([point, depth, focal], dim=1)


@torch.inference_mode()
def main(root: Path, dest: Path):
    torch.set_num_threads(1)
    start = monotonic()
    states = checkpoints()
    rgb, truth = panel()
    banks = {c: intervene(rgb, c) for c in CONTROLS}
    model = SmallGeometry().cpu().eval().requires_grad_(False)
    output = []
    for entry in states:
        model.load_state_dict(load_state(root, entry), strict=True)
        controls = []
        for images in banks.values():
            predictions = [model(chunk) for chunk in images.split(32)]
            pred = Geometry(*(torch.cat([getattr(p, k) for p in predictions]) for k in FIELDS))
            values = errors(pred, truth).unflatten(0, (len(LAYOUTS), WIDTH))
            if not torch.isfinite(values).all():
                raise ValueError("nonfinite loss")
            controls.append(values.numpy())
        output.append(np.stack(controls))
        print(entry["family"], entry["seed"], round(monotonic()-start, 2), flush=True)
    path = dest/"errors.npz"
    np.savez_compressed(path, errors=np.stack(output))
    record = dict(job=os.environ["SLURM_JOB_ID"], states=states, layouts=LAYOUTS, strata=STRATA,
                  controls=CONTROLS, arms=[-1, 1], metrics=["point", "depth", "focal"],
                  seconds=monotonic()-start, torch=torch.__version__, numpy=np.__version__,
                  sha256=sha(path))
    (dest/"manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
