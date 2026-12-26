"""Post hoc camera swap. Fix training, score-scene IDs and evaluation-scene IDs."""

import argparse
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, arm_indices
from .balanced_analysis import decision
from .balanced_run import write
from .motion import CHANGED, relation
from .motion_run import average, load_inputs, train_only
from .regime_run import angle_gradient, predicted_decrease
from .regimes import EVALUATE, TRAIN
from .rotation import intervene

PATH_KEYS = ("fixed", "varied")


def partner(pool: int) -> int:
    other, = [p for p in CHANGED if relation(pool, p) == "matched"]
    return other


def compare(scores: dict, errors: dict) -> dict:
    costs = {f"{src}_on_{dst}": decision(scores[src], errors[dst])[0]
             for src in PATH_KEYS for dst in PATH_KEYS}
    costs["fixed_gain"] = costs["varied_on_fixed"] - costs["fixed_on_fixed"]
    costs["varied_gain"] = costs["fixed_on_varied"] - costs["varied_on_varied"]
    return costs


def run(original: Path, changed: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    conditions, _ = load_inputs(original, changed, torch.float64)
    rows = {}
    for pool in CHANGED:
        train = train_only(conditions["varied"][pool])
        queries = {key: angle_gradient(train_only(data[partner(pool)]), list(range(TRAIN)))
                   for key, data in conditions.items()}
        combined = dict(weights=train["weights"])
        for field in ("features", "target"):
            evaluation = [conditions[k][pool][field][TRAIN:] for k in PATH_KEYS]
            combined[field] = torch.cat([train[field], *evaluation])
        orders = []
        for order in ORDERS:
            arms = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            delta = predicted_decrease(train, arms)
            scores = {key: (delta * q).sum((1, 2)).tolist() for key, q in queries.items()}
            angles = intervene(combined, arms, "adamw")["4"]
            errors = {key: [mean(row[i*EVALUATE:(i+1)*EVALUATE]) for row in angles]
                      for i, key in enumerate(PATH_KEYS)}
            orders.append(compare(scores, errors))
        rows[pool] = average(orders)
    write(output, dict(pools=rows, overall=average(list(rows.values()))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("original", "changed", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.original, args.changed, args.output)
