"""Train the fixed-token motion pilot only within a Trillium GPU allocation."""

import json
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .balance_data import EVAL, GRID, POLICIES, SEEDS, TRAIN, prepare, schedules
from .drone_data import sha
from .pretrain import BATCH, CHECKS, FIELDS, STEPS, batch, initialize, require_trillium, update
from .pretrain_model import metrics


def read(root, split):
    spec = json.loads((root/"seal.json").read_text())[split]
    path = root/f"{split}.npz"
    if sha(path) != spec["sha256"]:
        raise ValueError("changed rendered data")
    seeds, repeats = (TRAIN, 2) if split == "train" else (EVAL, 2*len(GRID))
    with np.load(path) as data:
        np.testing.assert_array_equal(data["seed"], np.repeat(seeds, repeats))
        np.testing.assert_array_equal(data["arm"], np.tile([-1, 1], len(seeds)*repeats//2))
        return {k: torch.as_tensor(data[k], device="cuda") for k in ("rgb", *FIELDS)}


@torch.no_grad()
def predict(model, data, shuffle=False):
    chunks = []
    for start in range(0, len(data["rgb"]), 64):
        images, labels = batch(data, slice(start, start+64))
        if shuffle:
            images = images[:, [0, 2, 3, 1]]
        pred = model(images)
        chunks.append(dict(rotation=pred.rotation, translation=pred.translation,
                           point=metrics(pred, labels)["point"]))
    return {key: torch.cat([item[key] for item in chunks]).cpu().numpy() for key in chunks[0]}


def run_arm(train, evaluation, dest, seed, policy, order):
    require_trillium()
    model, optim = initialize(seed, "cuda")
    indices = torch.as_tensor(order, device="cuda")
    losses, checkpoints = [], []
    for step in range(STEPS+1):
        if step:
            losses.append(update(model, optim, *batch(train, indices[step-1]), step))
        if step not in CHECKS:
            continue
        interval = float(torch.stack(losses).mean()) if losses else None
        if interval is not None and not np.isfinite(interval):
            raise FloatingPointError("nonfinite objective")
        losses.clear()
        stem = f"{seed}-{policy}-{step}"
        path = dest/f"{stem}.pt"
        torch.save(dict(model=model.state_dict(), optimizer=optim.state_dict(), step=step,
                        order=indices.cpu(), seed=seed, policy=policy), path)
        predictions = predict(model, evaluation)
        if step == STEPS:
            predictions.update({"shuffled_"+k: v for k, v in predict(model, evaluation, True).items()})
        output = dest/f"{stem}.npz"
        np.savez_compressed(output, **predictions)
        checkpoints.append(dict(step=step, state=sha(path), predictions=sha(output), loss=interval))
        print(stem, "point", float(predictions["point"].mean()), "loss", interval, flush=True)
    return dict(seed=seed, policy=policy, checks=checkpoints)


def main(root: Path, dest: Path):
    require_trillium()
    if (os.environ.get("SLURM_CLUSTER_NAME") != "grillium" or not os.environ.get("SLURM_JOB_ID")
            or not dest.resolve().is_relative_to(Path(os.environ["SCRATCH"]).resolve())):
        raise RuntimeError("expected a Trillium GPU job and scratch output")
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("expected a GPU")
    print("Preparing paired clips", flush=True)
    prepare(root)
    train, evaluation = (read(root, key) for key in ("train", "evaluation"))
    with np.load(root/"evaluation.npz") as z:
        np.savez_compressed(dest/"labels.npz", **{k: z[k] for k in z.files if k != "rgb"})
    plans = {seed: schedules(seed, len(TRAIN), BATCH, STEPS) for seed in SEEDS}
    np.savez_compressed(dest/"orders.npz", **{f"{seed}-{p}": plan[p]
                        for seed, plan in plans.items() for p in POLICIES})
    meta = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                numpy=np.__version__, steps=STEPS, batch=BATCH, data=sha(root/"seal.json"),
                labels=sha(dest/"labels.npz"), orders=sha(dest/"orders.npz"), arms=[])
    print("Starting", meta, flush=True)
    for i, seed in enumerate(SEEDS):
        for policy in POLICIES[::1 if i % 2 == 0 else -1]:
            arm = run_arm(train, evaluation, dest, seed, policy, plans[seed][policy])
            meta["arms"].append(arm)
            meta.update(elapsed=monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
            tmp = dest/"partial.json"
            tmp.write_text(json.dumps(meta, allow_nan=False, indent=2)+"\n")
            tmp.replace(dest/"training.json")
            print("Elapsed", round(meta["elapsed"], 2), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
