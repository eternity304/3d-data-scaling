"""Frozen released-model reference on the paired support panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import detail_panel
from .drone_data import sha
from .omega_diagnostic import CHECKPOINT, FRAMES, SIDE, WEIGHTS_SHA, load_frozen
from .reference_points import pack, sample_depth
from .support_panel import CONTROLS, LAYOUTS, WIDTH, intervene

INPUTS = ("native", "resized64")
BATCH = 4


def verify(root: Path, digest: str, *, detail: bool = False):
    path = root/"panel.json"
    if sha(path) != digest:
        raise ValueError("incorrect panel")
    meta = json.loads(path.read_text())
    layouts = detail_panel.LAYOUTS if detail else LAYOUTS
    if detail and (meta.get("filter") != detail_panel.FILTER or
                   meta.get("inputs") != list(detail_panel.INPUTS) or
                   meta.get("low_side") != detail_panel.LOW_SIDE):
        raise ValueError("wrong detail pipeline")
    names = {"low.npy", "truth.npy", *(f"{s}.npy" for s in layouts)}
    if (set(meta["files"]) != names or meta["layouts"] != list(layouts) or
            meta["controls"] != list(CONTROLS) or meta["side"] != SIDE or
            meta["checkpoint"] != WEIGHTS_SHA):
        raise ValueError("unexpected panel design")
    for name in names:
        if sha(root/name) != meta["files"][name]:
            raise ValueError(f"invalid panel file {name}")


def predict(model, bank: torch.Tensor, control: str) -> np.ndarray:
    from vggt_omega.utils.pose_enc import encoding_to_camera

    clips = intervene(bank, control)
    if control == "repeat":
        # Repeated anchors are identical across the motion grid.
        clips = clips[::WIDTH]
    rows = []
    for chunk in clips.split(BATCH):
        images = chunk.float()/255
        if images.shape[-1] != SIDE:
            images = F.interpolate(images.flatten(0, 1), size=(SIDE, SIDE),
                                   mode="bilinear", align_corners=False).unflatten(0, (-1, FRAMES))
        out = model(images)
        depth = sample_depth(out["depth"][:, 0, ..., 0].float())
        _, k = encoding_to_camera(out["pose_enc"].float(), (SIDE, SIDE))
        focal = k[:, 0, (0, 1), (0, 1)]/SIDE
        rows.append(torch.cat((depth, focal), dim=1))
    result = torch.cat(rows).cpu().numpy()
    pack(result[:, :-2], result[:, -2:])
    if control == "repeat":
        return result.repeat(WIDTH, axis=0)
    return result


@torch.inference_mode()
def run(root: Path, weights: Path, dest: Path, digest: str, *, detail: bool = False):
    torch.set_num_threads(1)
    torch.manual_seed(530)
    verify(root, digest, detail=detail)
    layouts = detail_panel.LAYOUTS if detail else LAYOUTS
    inputs = detail_panel.INPUTS if detail else INPUTS
    model = load_frozen(weights/CHECKPOINT, shapes_only=False)
    results = []
    for mode in inputs:
        if mode == "native":
            rgb = np.concatenate([np.load(root/f"{s}.npy") for s in layouts])
        else:
            rgb = np.load(root/"low.npy")
        bank = torch.from_numpy(rgb).cuda()
        controls = []
        for control in CONTROLS:
            controls.append(predict(model, bank, control))
            print(mode, control, flush=True)
        results.append(np.stack(controls))
    path = dest/"frozen.npz"
    np.savez_compressed(path, predictions=np.stack(results), truth=np.load(root/"truth.npy"))
    meta = dict(inputs=inputs, controls=CONTROLS, layouts=layouts, width=WIDTH, batch=BATCH,
                torch=torch.__version__, numpy=np.__version__, gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, peak_bytes=torch.cuda.max_memory_allocated(),
                checkpoint=WEIGHTS_SHA, panel=digest, sha256=sha(path))
    (dest/"frozen.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "dest"):
        parser.add_argument(name, type=Path)
    parser.add_argument("digest")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    run(args.root, args.weights, args.dest, args.digest, detail=args.detail)
