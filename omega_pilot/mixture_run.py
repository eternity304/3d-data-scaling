"""One-thread cache replay. Scores are fixed before reading any outcome."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .balance import ORDERS
from .mixture import assignments
from .motion import CHANGED, PATHS, views
from .motion_crossover import PATH_KEYS, partner
from .motion_run import load_inputs, train_only
from .regime_run import angle_gradient, predicted_decrease, write_rows
from .regimes import EVALUATE, TRAIN
from .rotation import intervene, readout
from .scene import CameraPath, overlap, render


def query_gradients(data: dict) -> torch.Tensor:
    """Return one gradient per scoring scene, averaging both baselines."""
    weights = data["weights"].repeat(TRAIN // 2, 1, 1).requires_grad_()
    _, angle = readout(weights, data["features"].unflatten(0, (-1, 2)),
                       data["target"].unflatten(0, (-1, 2)))
    grad, = torch.autograd.grad(angle.mean(1).sum(), weights)
    torch.testing.assert_close(grad.mean(0), angle_gradient(data, list(range(TRAIN))),
                               atol=1e-10, rtol=1e-10)
    return grad


def controls(pool: int, data: dict, path: CameraPath) -> dict[str, torch.Tensor]:
    weights = data["weights"].repeat(TRAIN, 1, 1).requires_grad_()
    loss, _ = readout(weights, data["features"][:, None], data["target"][:, None])
    grad, = torch.autograd.grad(loss.sum(), weights)
    visibility, turn = [], []
    for view in views(pool)[:TRAIN]:
        scene = render(view.seed, view.baseline, 96, path=path)
        visibility.append(overlap(scene))
        turn.append(np.arccos(np.clip(scene.poses[1:, 2, 2], -1, 1)).mean())
    return dict(norm=grad.flatten(1).norm(dim=1),
                visibility=torch.tensor(visibility, dtype=torch.float64),
                turn=torch.tensor(turn, dtype=torch.float64))


def forecasts(conditions: dict, training: str = "varied", *, paired: bool = False) -> list[dict]:
    if training not in PATH_KEYS:
        raise ValueError("unknown training direction")
    plans = []
    for pool in CHANGED:
        train = train_only(conditions[training][pool])
        own = angle_gradient(train, list(range(TRAIN)))
        queries = {k: query_gradients(train_only(conditions[k][partner(pool)])) for k in PATH_KEYS}
        if paired:
            queries.update({f"self_{k}": query_gradients(train_only(conditions[k][pool]))
                            for k in PATH_KEYS})
        path = PATHS[pool] if training == "varied" else CameraPath()
        baselines = controls(pool, train, path)
        for order in ORDERS:
            arms = torch.tensor(assignments(pool)).reshape(-1, 4, 4)[:, order]
            delta = predicted_decrease(train, arms).flatten(1)
            scores = {k: (delta @ q.flatten(1).T).tolist() for k, q in queries.items()}
            scores["train"] = (delta @ own.flatten()).tolist()
            for k, value in baselines.items():
                scores[k] = value[arms.flatten(1)].mean(1).tolist()
            plans.append(dict(pool=pool, order=order, arms=arms.tolist(), scores=scores))
    return plans


def evaluate(conditions: dict, plan: dict, training: str = "varied") -> dict:
    pool = plan["pool"]
    data = train_only(conditions[training][pool])
    for field in ("features", "target"):
        tests = [conditions[k][pool][field][TRAIN:] for k in PATH_KEYS]
        data[field] = torch.cat([data[field], *tests])
    arms = torch.tensor(plan["arms"])
    angles = np.asarray(intervene(data, arms, "adamw")["4"])
    errors = angles.reshape(len(arms), len(PATH_KEYS), EVALUATE).mean(-1)
    return dict(pool=pool, order=plan["order"],
                errors={k: column.tolist() for k, column in zip(PATH_KEYS, errors.T, strict=True)})


def run(original: Path, changed: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=False)
    conditions, _ = load_inputs(original, changed, torch.float64)
    plans = forecasts(conditions)
    write_rows(output / "predictions.jsonl", plans)
    write_rows(output / "outcomes.jsonl", [evaluate(conditions, p) for p in plans])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("original", "changed", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.original, args.changed, args.output)
