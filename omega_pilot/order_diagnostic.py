"""Compare frozen sensitivity predictions against the archived cross-order effects."""

import argparse
import json
from pathlib import Path

import numpy as np

from .order_panel import HELD_OUT, archive, centered, interaction
from .order_response import predict, project, response
from .tda_metrics import lds


def reconstruction(predicted: np.ndarray, actual: np.ndarray) -> float:
    """Fraction of squared variation recovered without fitting scale or direction."""
    denom = np.sum(actual**2)
    if denom <= 0:
        raise ValueError("no variation")
    return float(1 - np.sum((predicted-actual)**2)/denom)


def evaluate(predicted: np.ndarray, actual: np.ndarray) -> dict:
    if predicted.shape != actual.shape or len(actual) != len(HELD_OUT):
        raise ValueError("expected aligned held-out bank")
    def ranks(x, y):
        return {str(seed): lds(a, b, 0)["lds"]
                for seed, a, b in zip(HELD_OUT, x, y, strict=True)}

    raw = ranks(predicted, actual)
    px, ax = interaction(predicted), interaction(actual)
    residual = ranks(px, ax)
    return dict(per_order=raw, mean_lds=float(np.mean(list(raw.values()))),
                interaction_lds=float(np.mean(list(residual.values()))),
                interaction_recovered=reconstruction(px, ax),
                centered_recovered=reconstruction(centered(predicted), centered(actual)))


def analyze(actual: np.ndarray, forecasts: dict, epochs: np.ndarray) -> dict:
    summary = {k: evaluate(v, actual) for k, v in forecasts.items()}
    match = summary["matched"]
    wins = sum(v > summary["timing"]["per_order"][k] for k, v in match["per_order"].items())
    # Cross terms matter. These are contributions to total squared prediction variation.
    full = interaction(forecasts["matched"])
    by_epoch = []
    for x in epochs.transpose(1, 0, 2, 3):
        component = interaction(x)
        by_epoch.append(dict(share=float((component*full).sum()/(full**2).sum()),
                             alone=evaluate(x, actual)["mean_lds"],
                             without=evaluate(forecasts["matched"]-x, actual)["mean_lds"]))
    return dict(controls=summary, epochs=by_epoch, matched_wins=wins,
                screen=bool(wins >= 4 and match["interaction_recovered"] > 0))


def diagnose(path: Path, cache: Path) -> dict:
    import torch

    from .tda_run import gradient_matrix, load

    torch.set_num_threads(1)
    data, manifest = load(cache)
    if json.loads((path / "original/design.json").read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("cache design mismatch")
    grad = gradient_matrix(data.weights, data.x, data.y).numpy()
    query = gradient_matrix(data.weights, data.qx, data.qy).numpy()
    actual, schedules, removed = archive(path)
    lr = manifest["lr"]
    predictions, epochs = predict(grad, query, schedules[1:], removed, lr)
    result = analyze(actual[1:], predictions, epochs)
    batches = schedules[0]
    initial = project(grad, query, batches, response(grad[batches].mean(1)).full, lr).sum(0)
    with np.load(path / "original/scores.npz", allow_pickle=False) as f:
        original = f["trajectory"]
    result["check42"] = dict(frozen_vs_measured=lds(initial[removed].sum(1), actual[0], 0)["lds"],
                             frozen_vs_unrolled=lds(initial, original, 0)["lds"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.path, args.cache), allow_nan=False, indent=2))
