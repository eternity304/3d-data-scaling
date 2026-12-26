"""Run the paired width and supervision experiment on Trillium GPU."""

import json
import os
import sys
from itertools import product
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .fit_data import MOTIONS, NOVEL, OBJECTIVES, SEEDS, TRAIN, WIDTHS, bank
from .pretrain import CHECKS, FIELDS, PEAK, STEPS, batch, initialize, require_trillium, update


def prepare(dest: Path):
    data, labels = {}, {}
    for key, seeds in (("train", TRAIN), ("texture", TRAIN), ("novel", NOVEL)):
        rows = bank(seeds, retexture=key == "texture")
        np.savez(dest/f"{key}.npz", **rows)
        labels.update({f"{key}_{k}": v for k, v in rows.items() if k != "rgb"})
        data[key] = batch({k: torch.as_tensor(rows[k], device="cuda")
                           for k in ("rgb", *FIELDS)}, slice(None))
    np.savez_compressed(dest/"labels.npz", **labels)
    return data


@torch.no_grad()
def predict(model, images, mix=True):
    pred = model(images, mix_views=mix)
    return torch.cat((pred.rotation, pred.translation.unsqueeze(-1)), -1).cpu().numpy()


def run_arm(data, dest: Path, seed: int, width: int, objective: str) -> dict:
    require_trillium()
    model, optimizer = initialize(seed, "cuda", width=width)
    images, target = data["train"]
    stem = f"{seed}-{width}-{objective}"
    losses, trajectory, means = [], [], []
    for step in range(STEPS+1):
        if step:
            losses.append(update(model, optimizer, images, target, step,
                                 camera_only=objective == "camera"))
        if step in CHECKS:
            trajectory.append(predict(model, images))
            if losses:
                interval = torch.stack(losses)
                if not torch.isfinite(interval).all():
                    raise FloatingPointError("nonfinite loss")
                means.append(float(interval.mean()))
                losses.clear()
                print(stem, step, means[-1], flush=True)
    checkpoint, predictions = dest/f"{stem}.pt", dest/f"{stem}.npz"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), seed=seed,
                    width=width, objective=objective, step=STEPS), checkpoint)
    np.savez_compressed(predictions, train=np.stack(trajectory),
                        shuffled=predict(model, images[:, [0, 2, 3, 1]]),
                        isolated=predict(model, images, mix=False),
                        texture=predict(model, data["texture"][0]),
                        novel=predict(model, data["novel"][0]))
    return dict(seed=seed, width=width, objective=objective, loss=means,
                parameters=sum(p.numel() for p in model.parameters()),
                checkpoint=sha(checkpoint), predictions=sha(predictions))


def main(dest: Path):
    require_trillium()
    if (os.environ.get("SLURM_CLUSTER_NAME") != "grillium" or not os.environ.get("SLURM_JOB_ID")
            or not dest.resolve().is_relative_to(Path(os.environ["SCRATCH"]).resolve())
            or not torch.cuda.is_available()):
        raise RuntimeError("requires a Trillium GPU job and scratch output")
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    data = prepare(dest)
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                checks=CHECKS, steps=STEPS, peak=PEAK, batch=len(TRAIN)*len(MOTIONS),
                files={p.name: sha(p) for p in dest.glob("*.npz")}, arms=[])
    print("Starting", meta, flush=True)
    factors = list(product(WIDTHS, OBJECTIVES))
    for i, seed in enumerate(SEEDS):
        for width, objective in factors[::1 if i == 0 else -1]:
            meta["arms"].append(run_arm(data, dest, seed, width, objective))
            meta.update(elapsed=monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            tmp = dest/"partial.json"
            tmp.write_text(json.dumps(meta, allow_nan=False, indent=2)+"\n")
            tmp.replace(dest/"training.json")
            print("Elapsed", round(meta["elapsed"], 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
