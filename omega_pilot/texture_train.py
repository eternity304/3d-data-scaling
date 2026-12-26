"""Run the matched training texture experiment on Trillium GPU."""

import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .fit_train import predict
from .texture_data import BANKS, BATCH, POLICIES, SEEDS, TRAIN, render_block, schedule, verify
from .pretrain import CHECKS, FIELDS, PEAK, STEPS, batch, initialize, require_trillium, update


def prepare(dest: Path):
    data, labels = {}, {}
    for key, specs in BANKS.items():
        blocks = [render_block(spec) for spec in specs]
        rows = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        verify(rows, key)
        np.savez(dest/f"{key}.npz", **rows)
        labels.update({f"{key}_{k}": v for k, v in rows.items() if k != "rgb"})
        data[key] = {k: torch.as_tensor(rows[k], device="cuda") for k in ("rgb", *FIELDS)}
    np.savez_compressed(dest/"labels.npz", **labels)
    return data


def evaluate(model, images: torch.Tensor) -> np.ndarray:
    return np.concatenate([predict(model, chunk) for chunk in images.split(64)])


def run_arm(data, dest: Path, seed: int, policy: str, order: np.ndarray) -> dict:
    require_trillium()
    model, optimizer = initialize(seed, "cuda")
    stem = f"{seed}-{policy}"
    train = data["train"]
    probe = np.sort(order[:len(TRAIN)])
    indices = (probe[:, None]*BATCH + np.arange(BATCH)).ravel()
    common = train["rgb"][torch.as_tensor(indices, device="cuda")].float()/255
    losses, trajectory, means = [], [], []
    for step in range(STEPS+1):
        if step:
            start = int(order[step-1])*BATCH
            losses.append(update(model, optimizer, *batch(train, slice(start, start+BATCH)), step))
        if step in CHECKS:
            trajectory.append(predict(model, common))
            if losses:
                interval = torch.stack(losses)
                if not torch.isfinite(interval).all():
                    raise FloatingPointError("nonfinite loss")
                means.append(float(interval.mean()))
                losses.clear()
                print(stem, step, means[-1], flush=True)
    checkpoint, predictions = dest/f"{stem}.pt", dest/f"{stem}.npz"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), seed=seed,
                    policy=policy, order=torch.from_numpy(order), step=STEPS), checkpoint)
    result = dict(common=np.stack(trajectory))
    for split in ("fresh", "novel"):
        images = data[split]["rgb"].float()/255
        result[split] = evaluate(model, images)
        result[split+"_shuffled"] = evaluate(model, images[:, [0, 2, 3, 1]])
    np.savez_compressed(predictions, **result)
    return dict(seed=seed, policy=policy, loss=means,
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
    orders = {f"{s}-{p}": v for s in SEEDS for p, v in schedule(s).items()}
    np.savez_compressed(dest/"orders.npz", **orders)
    meta = dict(job=os.environ["SLURM_JOB_ID"], gpu=torch.cuda.get_device_name(),
                torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                checks=CHECKS, steps=STEPS, peak=PEAK, batch=BATCH, width=64,
                files={p.name: sha(p) for p in dest.glob("*.npz")}, arms=[])
    print("Starting", meta, flush=True)
    for i, seed in enumerate(SEEDS):
        for policy in POLICIES[::1 if i % 2 == 0 else -1]:
            meta["arms"].append(run_arm(data, dest, seed, policy, orders[f"{seed}-{policy}"]))
            meta.update(elapsed=monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            tmp = dest/"partial.json"
            tmp.write_text(json.dumps(meta, allow_nan=False, indent=2)+"\n")
            tmp.replace(dest/"training.json")
            print("Elapsed", round(meta["elapsed"], 2), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
