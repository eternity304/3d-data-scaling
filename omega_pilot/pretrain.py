"""Paired fixed-token runs, including restartable AdamW states and negative controls."""

import json
import math
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .pretrain_data import SPLITS
from .pretrain_model import Geometry, SmallGeometry, camera_terms, metrics

BATCH, STEPS = 20, 1000
SIZES, SEEDS = (200, 2000), (74001, 74002)
CHECKS = (0, 100, 500, 900, STEPS)
PEAK = 2.e-4
FIELDS = ("rotation", "translation", "depth", "focal")


def read(root: Path, split: str, device: str) -> dict:
    seal = json.loads((root/"seal.json").read_text())[split]
    path = root/f"{split}.npz"
    if sha(path) != seal["sha256"]:
        raise ValueError("data changed")
    start, n = SPLITS[split]
    with np.load(path) as data:
        if not np.array_equal(data["seed"], np.arange(start, start+n)):
            raise ValueError("wrong seeds")
        return {k: torch.as_tensor(data[k], device=device) for k in ("rgb", *FIELDS)}


def batch(data: dict, index) -> tuple[torch.Tensor, Geometry]:
    return data["rgb"][index].float()/255, Geometry(*(data[k][index] for k in FIELDS))


def schedule(n: int, seed: int) -> torch.Tensor:
    if n % BATCH or (BATCH*STEPS) % n:
        raise ValueError("expected complete epochs")
    gen = torch.Generator().manual_seed(seed+10000)
    return torch.cat([torch.randperm(n, generator=gen)
                      for _ in range(BATCH*STEPS//n)]).view(STEPS, BATCH)


def rate(step: int) -> float:
    warm = STEPS//20
    if not 1 <= step <= STEPS:
        raise ValueError("step outside schedule")
    if step <= warm:
        return PEAK*step/warm
    return PEAK*(1+math.cos(math.pi*(step-warm)/(STEPS-warm)))/2


def initialize(seed: int, device: str, *, width: int = 64):
    torch.manual_seed(seed)
    model = SmallGeometry(width=width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK, weight_decay=.01,
                                  fused=device == "cuda")
    return model, optimizer


def update(model, optimizer, images, target, step: int, weights=None, *, camera_only: bool = False):
    optimizer.param_groups[0]["lr"] = rate(step)
    optimizer.zero_grad(set_to_none=True)
    pred = model(images)
    if camera_only:
        _, r, t = camera_terms(pred, target)
        loss = 10*r + 10*t
    else:
        loss = metrics(pred, target)["loss"]
    objective = loss.mean() if weights is None else (loss*weights).mean()
    objective.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    return objective.detach()


@torch.no_grad()
def measure(model, data: dict, n: int, control="intact") -> dict:
    rgb, target = batch(data, slice(0, n))
    if control == "shift":
        rgb = rgb.roll(1, 0)
    elif control == "shuffle_support":
        rgb = rgb[:, [0, 2, 3, 1]]
    elif control != "intact":
        raise ValueError("unknown control")
    result = metrics(model(rgb), target)
    return {k: float(v.mean()) for k, v in result.items()}


@torch.no_grad()
def constant(train, score, n):
    """Training-only mean depth map and focal length, stationary camera."""
    _, target = batch(score, slice(None))
    pred = Geometry(torch.eye(3, device=target.depth.device).expand_as(target.rotation),
                    torch.zeros_like(target.translation),
                    train["depth"][:n].mean(0).expand_as(target.depth),
                    train["focal"][:n].mean().expand_as(target.focal))
    return {k: float(v.mean()) for k, v in metrics(pred, target).items()}


def require_trillium() -> None:
    """From-scratch runs are restricted to the user's designated cluster."""
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "").lower()
    if cluster != "grillium" and cluster.split("-")[0].split("_")[0] != "trillium":
        raise RuntimeError("From-scratch pretraining requires a verified Trillium allocation")


def run_arm(train: dict, score: dict, n: int, seed: int, dest: Path) -> dict:
    require_trillium()
    model, optimizer = initialize(seed, "cuda")
    order = schedule(n, seed).cuda()
    arm = dict(seed=seed, size=n, parameters=sum(p.numel() for p in model.parameters()),
               constant=constant(train, score, n), checks=[])
    history = []
    for step in range(STEPS+1):
        if step:
            history.append(update(model, optimizer, *batch(train, order[step-1]), step))
        if step not in CHECKS:
            continue
        file = dest/f"arm-{seed}-{n}-{step}.pt"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        seed=seed, step=step, order=order.cpu(), size=n), file)
        report = dict(step=step, path=file.name, sha256=sha(file),
                      train=measure(model, train, 128), score=measure(model, score, 128),
                      shift=measure(model, score, 128, "shift"),
                      swapped=measure(model, score, 128, "shuffle_support"))
        if history:
            losses = torch.stack(history)
            if not torch.isfinite(losses).all():
                raise FloatingPointError("nonfinite training loss")
            report["interval_loss"] = float(losses.mean())
            history.clear()
        arm["checks"].append(report)
        print(seed, n, step, report["score"], flush=True)
    return arm


def main(root: Path, dest: Path):
    require_trillium()
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    train, score = (read(root, key, "cuda") for key in ("train", "score"))
    results = dict(data=root.name, seal=sha(root/"seal.json"), torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, batch=BATCH,
                   steps=STEPS, peak=PEAK, checkpoints=CHECKS, arms=[])
    for seed in SEEDS:
        for size in SIZES:
            results["arms"].append(run_arm(train, score, size, seed, dest))
            results.update(elapsed=monotonic()-start,
                           peak_mib=torch.cuda.max_memory_allocated()/2**20)
            (dest/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
