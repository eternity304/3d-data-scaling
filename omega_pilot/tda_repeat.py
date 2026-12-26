"""Replay fixed top removals on additional data orders without recomputing scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .balanced_run import write
from .tda_design import METHODS, order, proponents, removals
from .tda_run import load, replay

REPEAT_SEEDS = (44, 45, 46, 47)


def run(cache: Path, original: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, design = load(cache)
    if json.loads((original / "design.json").read_text()) != json.loads(json.dumps(design)):
        raise ValueError("reference bank mismatch")
    with np.load(original / "scores.npz", allow_pickle=False) as scores:
        top = {k: proponents(scores[k]) for k in METHODS}
    if {k: v.tolist() for k, v in top.items()} != json.loads((original / "top.json").read_text()):
        raise ValueError("reference selections changed")
    output.mkdir(exist_ok=False)
    write(output / "orders.json", {s: order(s).tolist() for s in REPEAT_SEEDS})
    for seed in REPEAT_SEEDS:
        result = replay(data, torch.from_numpy(order(seed)), top)
        if len(result["bank"]) != len(removals()):
            raise ValueError("invalid bank length")
        write(output / f"seed-{seed}.json", result)
        print("Finished", seed, result["retrains"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache", "original", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.cache, args.original, args.output)
