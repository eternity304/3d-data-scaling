"""Audit and compare balanced camera selection policies using standard Python."""

import json
import math
import sys
from pathlib import Path
from statistics import mean

from .balance import ORDERS, PAIRS, POOLS

METHODS = ("adamw", "sgd")
CONTROLS = ("norm", "visibility", "yaw")
RULES = (*CONTROLS, "dot", "matched", "other_query")


def decision(scores: list[float], errors: list[float]) -> tuple[float, float, float]:
    """Mean regret, fractional wins and mean absolute gap over complementary pairs."""
    if len(errors) != len(scores) or not errors or len(errors) % 2:
        raise ValueError("unpaired values")
    if not all(math.isfinite(v) for v in scores + errors):
        raise ValueError("nonfinite result")
    regret, wins, gaps = [], [], []
    for j in range(0, len(scores), 2):
        prediction = scores[j + 1] - scores[j]
        advantage = errors[j] - errors[j + 1]
        gap = abs(advantage)
        correct = float(prediction * advantage > 0)
        regret.append(gap / 2 if prediction == 0 else gap * (1 - correct))
        wins.append(0.5 if gap <= 1e-6 or prediction == 0 else correct)
        gaps.append(gap)
    return mean(regret), mean(wins), mean(gaps)


def compare(rows: list[tuple[dict, dict]], horizon: str, offset: int) -> dict:
    output = {}
    for rule in RULES:
        # Within each pool, average the two order-specific decisions.
        metrics = []
        for pred, measured in rows:
            angles = measured[horizon]
            if len(angles) != 2 * PAIRS or any(len(a) != 8 for a in angles):
                raise ValueError("wrong number of arms or query scenes")
            errors = [mean(a[offset:offset+4]) for a in angles]
            metrics.append(decision(pred["predicted"][horizon][rule], errors))
        regrets, wins, gaps = zip(*metrics)
        by_pool = [mean(regrets[2*i:2*i+2]) for i in POOLS]
        output[rule] = dict(regret=mean(by_pool), hit_rate=mean(wins), pools=by_pool)
    best = min(CONTROLS, key=lambda k: output[k]["regret"])
    base = output[best]["regret"]
    matched = output["matched"]
    return dict(rules=output, mean_gap=mean(gaps), best_control=best,
                reduction=1 - matched["regret"] / base if base else None,
                pools_better=sum(a < b for a, b in zip(matched["pools"], output[best]["pools"])))


def summarize(root: Path) -> dict:
    def load(name):
        return json.loads((root / name).read_text())

    if load("complete.json")["arms"] != len(POOLS)*len(ORDERS)*len(METHODS)*PAIRS*2:
        raise ValueError("unexpected experiment size")
    rows = list(zip(load("predictions.json"), load("outcomes.json"), strict=True))
    expected = [(pool, order, method) for pool in POOLS for order in ORDERS for method in METHODS]
    observed = [(x["pool"], tuple(x["order"]), x["method"]) for x, _ in rows]
    if observed != expected:
        raise ValueError("unexpected pool, order or optimizer")
    results = {}
    for method in METHODS:
        subset = [(p, m) for p, m in rows if p["method"] == method]
        results[method] = {
            f"{role}_{step}": compare(subset, step, offset)
            for role, offset in (("score", 0), ("dev", 4)) for step in ("1", "4")
        }
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
