"""Frozen camera-only readout on the sealed, CPU-qualified panel."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .factor_gate import assess, load_bank
from .factor_panel import SIZE
from .omega_diagnostic import WEIGHTS_SHA, load_frozen


def verified(folder: Path):
    archive = Path(__file__).resolve().parents[1]/"research"/folder.name
    if sha(folder/"manifest.json") != sha(archive/"manifest.json"):
        raise ValueError("changed CPU manifest")
    if not assess(load_bank(folder, clips=True))["eligible"]:
        raise ValueError("CPU panel failed the geometry checks")


@torch.inference_mode()
def run(folder: Path, weights: Path, dest: Path):
    from vggt_omega.utils.pose_enc import encoding_to_camera

    start = monotonic()
    torch.manual_seed(530)
    torch.set_num_threads(1)
    verified(folder)
    model = load_frozen(weights, shapes_only=False)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("expected frozen checkpoint")
    rows = json.loads((folder/"manifest.json").read_text())["files"]
    codes, poses, cameras = [], [], []
    for i, row in enumerate(rows):
        data = torch.from_numpy(np.load(folder/row["name"])).cuda().float()/255
        for batch in (data[:4], data[[0, 4, 5, 6]]):
            code = model(batch)["pose_enc"].float()
            ext, intr = encoding_to_camera(code, (SIZE, SIZE))
            codes.append(code[0])
            poses.append(ext[0])
            cameras.append(intr[0])
        if (i+1) % 48 == 0:
            torch.cuda.synchronize()
            print(i+1, "pairs", round(monotonic()-start, 2), flush=True)
    arrays = {key: torch.stack(x).cpu().numpy() for key, x in
              (("codes", codes), ("poses", poses), ("cameras", cameras))}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("nonfinite camera outputs")
    path = dest/"predictions.npz"
    np.savez_compressed(path, **arrays)
    meta = dict(source=folder.name, cache=sha(folder/"manifest.json"), checkpoint=WEIGHTS_SHA,
                seed=530, modes=["intact", "swap"], sha256=sha(path), torch=torch.__version__,
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                elapsed=monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (dest/"manifest.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
