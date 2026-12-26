"""Read both unmodified releases on the sealed reversal inputs in one allocation."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .omega_diagnostic import CHECKPOINT, WEIGHTS_SHA, load_frozen
from .reversal_panel import ARMS, GROUPS, SEEDS
from .reversal_prepare import assess, load_bank

ORIGINAL = "vggt_omega_1b_512.pt"
ORIGINAL_SHA = "c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934"
READOUTS = (("reproduction", 416, WEIGHTS_SHA), ("original", 512, ORIGINAL_SHA),
            ("original_same_pixels", 416, ORIGINAL_SHA))


def verify(root: Path):
    manifest = Path(__file__).resolve().parents[1]/"research"/root.name/"manifest.json"
    if sha(manifest) != sha(root/"manifest.json"):
        raise ValueError("unrecognized CPU manifest")
    if not assess(load_bank(root, clips=True))["eligible"]:
        raise ValueError("geometry checks failed")


@torch.inference_mode()
def infer(model, folder, size, batch_size=4):
    from vggt_omega.utils.pose_enc import encoding_to_camera

    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("expected a frozen model")
    outputs = []
    for seed in SEEDS:
        x = np.load(folder/f"{seed}-{size}.npy")
        if x.dtype != np.uint8 or x.shape != (len(GROUPS)*len(ARMS), 4, 3, size, size):
            raise ValueError("unexpected clip schema")
        for batch in torch.from_numpy(x).split(batch_size):
            codes = model(batch.cuda().float()/255)["pose_enc"].float()
            if codes.shape != (len(batch), 4, 9):
                raise ValueError("unexpected camera layout")
            outputs.append(codes)
    codes = torch.cat(outputs)
    ext, intr = encoding_to_camera(codes, (size, size))
    data = {k: v.cpu().numpy() for k, v in (("codes", codes), ("poses", ext), ("intrinsics", intr))}
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("invalid camera predictions")
    return data


@torch.inference_mode()
def run(root: Path, checkpoints: Path, dest: Path):
    start = monotonic()
    torch.manual_seed(530)
    torch.set_num_threads(1)
    verify(root)
    original = checkpoints/ORIGINAL
    if sha(original) != ORIGINAL_SHA:
        raise ValueError("wrong original checkpoint")
    print("Verified panel and original release", round(monotonic()-start, 2), flush=True)
    model = load_frozen(checkpoints/CHECKPOINT, shapes_only=False)
    files = []
    for name, size, digest in READOUTS:
        if name == "original":
            weights = torch.load(original, weights_only=True, map_location="cpu", mmap=True)
            model.load_state_dict(weights, strict=True)
            del weights
        print("Starting", name, round(monotonic()-start, 2), flush=True)
        path = dest/f"{name}.npz"
        np.savez_compressed(path, **infer(model, root, size))
        files.append(dict(name=name, size=size, checkpoint=digest, sha256=sha(path)))
        print("Completed", name, round(monotonic()-start, 2), flush=True)
    record = dict(source=root.name, cache=sha(root/"manifest.json"), files=files, batch=4,
                  seed=530, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  elapsed=monotonic()-start)
    (dest/"manifest.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
