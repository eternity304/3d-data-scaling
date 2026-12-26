"""Direction reversal and equal-exposure comparisons from compact CPU logs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .balance import ORDERS
from .mixture import GRID, N_PAIRS
from .mixture_analysis import average, measure, mix, policies
from .motion import CHANGED

DIRECTIONS = ("fixed", "varied")


def endpoint_gap(errors: np.ndarray) -> float:
    """Absolute change in mean angle when switching between complementary arms."""
    return float(np.abs(errors[1::2] - errors[::2]).mean())


def compare(scores: dict, errors: dict) -> dict:
    result = []
    for p in GRID:
        rules = policies(scores, p)
        rules.update(self_weighted=mix(scores["self_fixed"], scores["self_varied"], p),
                     self_equal=mix(scores["self_fixed"], scores["self_varied"], 4))
        for prefix in ("", "self_"):
            x, y = (scores[prefix + k + "_8"] for k in DIRECTIONS)
            rules[prefix + "weighted_8"] = mix(x, y, p)
            rules[prefix + "equal_8"] = mix(x, y, 4)
        target = mix(errors["fixed"], errors["varied"], p)
        result.append({k: measure(score, target) for k, score in rules.items()})
    return dict(gaps={k: endpoint_gap(errors[k]) for k in DIRECTIONS}, main=average(result))


def ratios(by_training: dict) -> dict:
    """Divide after averaging over orders to avoid overweighting small gaps."""
    result = {}
    for training, other in (DIRECTIONS, DIRECTIONS[::-1]):
        gaps = by_training[training]["gaps"]
        if gaps[training] <= 0:
            raise ValueError("undefined ratio for zero on-path gap")
        result[training] = gaps[other] / gaps[training]
    return result


def summarize(root: Path) -> dict:
    def read(name):
        return [json.loads(row) for row in (root / f"{name}.jsonl").read_text().splitlines()]

    expected = [(k, p, o) for k in DIRECTIONS for p in CHANGED for o in ORDERS]
    rows = {}
    for key, plan, outcome in zip(expected, read("predictions"), read("outcomes"), strict=True):
        for row in (plan, outcome):
            if (row["training"], row["pool"], tuple(row["order"])) != key:
                raise ValueError("mismatched comparison")
        scores = {k: np.asarray(v) for k, v in plan["scores"].items()}
        errors = {k: np.asarray(v) for k, v in outcome["errors"].items()}
        if any(x.shape != (2*N_PAIRS,) for x in (*scores.values(), *errors.values())):
            raise ValueError("incomplete assignment set")
        rows[key] = compare(scores, errors)

    pools = {p: {k: average([rows[k, p, o] for o in ORDERS]) for k in DIRECTIONS} for p in CHANGED}
    by_path = {k: average([v[k] for v in pools.values()]) for k in DIRECTIONS}
    effects = {p: ratios(results) for p, results in pools.items()}
    count = sum(min(row.values()) > 1 for row in effects.values())
    costs = average(list(by_path.values()))["main"]
    exposure = {k: costs[k + "_8"]["pair"] - costs["self_" + k + "_8"]["pair"]
                for k in ("weighted", "equal")}
    return dict(paths=by_path, ratios=effects, reversals=count, passed=count >= 5,
                partner_minus_self_8=exposure, overall=costs,
                gaps={p: {k: v[k]["gaps"] for k in DIRECTIONS} for p, v in pools.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), allow_nan=False, indent=2))
