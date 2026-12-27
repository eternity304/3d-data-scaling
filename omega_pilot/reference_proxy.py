"""Reproduce the previous frozen errors before comparing scale-normalized clouds."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

from .drone_data import sha
from .pretrain_model import SmallGeometry
from .reference_points import pack, points
from .support_panel import (CONTROLS, LAYOUTS, SOURCES, WIDTH, checkpoints, intervene,
                            load_state, panel)


@torch.inference_mode()
def run(root: Path, dest: Path):
    torch.set_num_threads(1)
    rgb, truth = panel()
    model = SmallGeometry().cpu().eval().requires_grad_(False)
    banks = [intervene(rgb, mode) for mode in CONTROLS]
    states = checkpoints()
    archive = SOURCES/"support-29643"
    if sha(archive/"errors.npz") != json.loads((archive/"manifest.json").read_text())["sha256"]:
        raise ValueError("invalid proxy reference")
    with np.load(archive/"errors.npz") as data:
        previous = data["errors"][..., 0]
    results = []
    target = truth.points()[:, 0].numpy()
    for i, state in enumerate(states):
        model.load_state_dict(load_state(root, state), strict=True)
        controls = []
        for bank in banks:
            outputs = [model(chunk) for chunk in bank.split(32)]
            z = torch.cat([x.depth[:, 0] for x in outputs]).flatten(1).numpy()
            f = torch.cat([x.focal for x in outputs])[:, None].expand(-1, 2).numpy()
            controls.append(pack(z, f))
        pred = np.stack(controls)
        error = np.linalg.norm(points(pred[..., :-2], pred[..., -2:])-target, axis=-1).mean(-1)
        np.testing.assert_allclose(error, previous[i].reshape(len(CONTROLS), -1), atol=1e-6, rtol=0)
        results.append(pred)
        print(state["family"], state["seed"], flush=True)
    path = dest/"proxy.npz"
    np.savez_compressed(path, predictions=np.stack(results), truth=truth.depth[:, 0].flatten(1).numpy())
    meta = dict(states=states, controls=CONTROLS, layouts=LAYOUTS, width=WIDTH,
                numpy=np.__version__, torch=torch.__version__, sha256=sha(path))
    (dest/"proxy.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
