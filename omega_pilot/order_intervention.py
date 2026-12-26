"""Finite exposure and optimizer interventions on the same pre-recorded schedules."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .balanced_run import write
from .order_panel import HELD_OUT, archive
from .rotation import readout
from .run import RATES
from .tda_design import EPOCHS, N
from .tda_run import Data, load, query_loss

MODES = ("full", "early", "late", "fixed")


def path(data: Data, batches: Tensor, masks: Tensor, mode: str,
         intact: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
    """Simulate independent runs. Save denominator history for the intact run only."""
    if mode not in MODES or len(batches) % EPOCHS:
        raise ValueError("invalid intervention")
    if (mode == "fixed") != (intact is not None):
        raise ValueError("only fixed mode requires intact denominators")
    save = mode == "full" and len(masks) == 1 and bool(torch.all(masks == 1))
    w = data.weights.repeat(len(masks), 1, 1)
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    history = []
    for t, ids in enumerate(batches, 1):
        early = t <= len(batches)//EPOCHS
        loss, _ = readout(w.requires_grad_(), data.x[None, ids], data.y[None, ids])
        if mode in ("full", "fixed") or (mode == "early") == early:
            loss = loss * masks[:, ids]
        grad, = torch.autograd.grad(loss.mean(1).sum(), w)
        m = .9*m + .1*grad
        if intact is None:
            v = .999*v + .001*grad.square()
            denominator = (v/(1 - .999**t)).sqrt() + 1e-8
            if save:
                history.append(denominator[0])
        else:
            denominator = intact[t-1]
        w = w.detach() - RATES["adamw"] * m / (1 - .9**t) / denominator
    return query_loss(data, w), torch.stack(history) if save else None


def run(cache: Path, source: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, design = load(cache)
    if json.loads((source/"original/design.json").read_text()) != json.loads(json.dumps(design)):
        raise ValueError("design mismatch")
    observed, schedules, removed = archive(source)
    masks = torch.ones(len(removed), N, dtype=data.x.dtype)
    masks.scatter_(1, torch.from_numpy(removed), 0.)
    results = {mode: [] for mode in MODES}
    checks = {}
    for i, seed in enumerate(HELD_OUT, 1):
        batches = torch.from_numpy(schedules[i])
        intact, history = path(data, batches, torch.ones_like(masks[:1]), "full")
        previous = source / ("original" if i == 1 else "repeat") / f"seed-{seed}.json"
        baseline = np.array(json.loads(previous.read_text())["intact"])
        np.testing.assert_allclose(intact.numpy()[0], baseline, atol=1e-12, rtol=0)
        for mode in MODES:
            reference = history if mode == "fixed" else None
            arms = [path(data, batches, block, mode, reference)[0] for block in masks.split(16)]
            delta = (torch.cat(arms)-intact).numpy()
            if not np.isfinite(delta).all():
                raise ValueError("non-finite removal loss")
            if mode == "full":
                np.testing.assert_allclose(delta, observed[i], rtol=0, atol=1e-12)
                checks[seed] = dict(intact=float(np.max(np.abs(intact.numpy()[0]-baseline))),
                                    removal=float(np.max(np.abs(delta-observed[i]))))
            results[mode].append(delta)
        print("Verified", seed, checks[seed], flush=True)
    write(output / "checks.json", checks)
    np.savez_compressed(output / "effects.npz", seeds=HELD_OUT,
                        **{k: np.stack(v) for k, v in results.items() if k != "full"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache", "source", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.cache, args.source, args.output)
