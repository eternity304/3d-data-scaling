"""Cross the training and evaluation directions on the same mask choices."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .mixture_run import evaluate, forecasts
from .motion_crossover import PATH_KEYS
from .motion_run import load_inputs
from .regime_run import write_rows


def compress(plan: dict) -> dict:
    """Keep only the predeclared full and first-eight forecast means."""
    row = {k: plan[k] for k in ("pool", "order")}
    scores = {}
    for k, values in plan["scores"].items():
        x = np.asarray(values)
        if x.ndim == 2:
            scores[k] = x.mean(1).tolist()
            scores[k + "_8"] = x[:, :8].mean(1).tolist()
        else:
            scores[k] = values
    return dict(row, scores=scores)


def run(original: Path, changed: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=False)
    conditions, _ = load_inputs(original, changed, torch.float64)
    plans = {k: forecasts(conditions, k, paired=True) for k in PATH_KEYS}
    predictions = [dict(training=k, **compress(p)) for k in PATH_KEYS for p in plans[k]]
    write_rows(output / "predictions.jsonl", predictions)
    results = [dict(training=k, **evaluate(conditions, p, k)) for k in PATH_KEYS for p in plans[k]]
    write_rows(output / "outcomes.jsonl", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("original", "changed", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.original, args.changed, args.output)
