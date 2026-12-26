"""Make all decisions before using evaluation features. CPU replay only."""

import argparse
import json
from pathlib import Path

import torch

from .balance import ORDERS, arm_indices
from .regimes import EVALUATE, SCORE, STUDIES, TRAIN, query_indices
from .rotation import intervene, optimizer, readout


def angle_gradient(data: dict, selected: list[int]) -> torch.Tensor:
    w = data["weights"][None].requires_grad_()
    _, angle = readout(w, data["features"][None, selected], data["target"][None, selected])
    grad, = torch.autograd.grad(angle.mean(), w)
    return grad[0]


def predicted_decrease(data: dict, arms: torch.Tensor) -> torch.Tensor:
    """Frozen-gradient AdamW forecast. No trajectory or evaluation outcomes required."""
    weight = data["weights"]
    train_w = weight.repeat(TRAIN, 1, 1).requires_grad_()
    losses, _ = readout(train_w, data["features"][:TRAIN, None], data["target"][:TRAIN, None])
    grad, = torch.autograd.grad(losses.sum(), train_w)
    w = weight.repeat(len(arms), 1, 1)
    opt = optimizer(w, "adamw")
    for batch in arms.unbind(1):
        w.grad = grad[batch].mean(1)
        opt.step()
    return weight - w


def predict(data: dict, pool: int, arms: torch.Tensor) -> dict:
    delta = predicted_decrease(data, arms)
    return {rule: (delta * angle_gradient(data, ids)).sum((1, 2)).tolist()
            for rule, ids in query_indices(pool).items()}


def partition(data: dict, evaluation: bool) -> dict:
    """Omit evaluation features when scoring and scoring features when fitting."""
    result = {"weights": data["weights"]}
    for key in ("features", "target"):
        x = data[key]
        if len(x) != TRAIN + SCORE + EVALUATE:
            raise ValueError("need complete paired pool")
        result[key] = torch.cat((x[:TRAIN], x[-EVALUATE:])) if evaluation else x[:TRAIN+SCORE]
    return result


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")


def run(root: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=True)
    contexts, predictions = [], []
    for pool in STUDIES:
        data = torch.load(root / f"cache-{pool}.pt", map_location="cpu", weights_only=True)
        for order in ORDERS:
            arms = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            predictions.append(dict(pool=pool, order=order,
                                    scores=predict(partition(data, False), pool, arms)))
            contexts.append((pool, order, arms, partition(data, True)))
    write_rows(output / "predictions.jsonl", predictions)
    outcomes = []
    for pool, order, arms, data in contexts:
        result = intervene(data, arms, "adamw")["4"]
        outcomes.append(dict(pool=pool, order=order, angles=result))
    write_rows(output / "outcomes.jsonl", outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.cache, args.output)
