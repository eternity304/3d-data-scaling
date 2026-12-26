"""Offline mixed-motion decisions using only saved predictions and errors."""

import argparse
import json
from pathlib import Path

import numpy as np

from .balance import ORDERS
from .mixture import BUDGETS, GRID, N_PAIRS, assignments, permutations
from .motion import CHANGED


def mix(original: np.ndarray, redirected: np.ndarray, eighths: int) -> np.ndarray:
    if eighths not in range(9):
        raise ValueError("expected 0 to 8 eighths")
    return ((8-eighths)*original + eighths*redirected)/8


def measure(scores: np.ndarray, errors: np.ndarray) -> dict[str, float]:
    """Average over choices and optional leading resampling dimensions."""
    if scores.shape[-1] != len(errors) or len(errors) % 8:
        raise ValueError("expected complete eight-way choices")
    if not np.isfinite(scores).all() or not np.isfinite(errors).all():
        raise ValueError("nonfinite choice")
    result = {}
    for size, key in ((2, "pair"), (8, "eight")):
        candidates = scores.reshape(*scores.shape[:-1], -1, size)
        loss = errors.reshape(-1, size)
        winners = candidates == candidates.max(-1, keepdims=True)
        weights = winners / winners.sum(-1, keepdims=True)
        gaps = loss - loss.min(-1, keepdims=True)
        result[key] = float((weights * gaps).sum(-1).mean())
        if size == 2:
            hit = (weights * (gaps == 0)).sum(-1)
            result["hit"] = float(np.where(gaps.max(-1) <= 1e-6, .5, hit).mean())
    return result


def average(rows: list[dict]) -> dict:
    return {k: (average([row[k] for row in rows]) if isinstance(v, dict)
                else float(np.mean([row[k] for row in rows])))
            for k, v in rows[0].items()}


def policies(scores: dict, p: int) -> dict:
    x, y = (scores[k].mean(axis=1) if scores[k].ndim == 2 else scores[k]
            for k in ("fixed", "varied"))
    return dict(weighted=mix(x, y, p), equal=mix(x, y, 4), original=x, redirected=y,
                majority=mix(x, y, 4 if p == 4 else 8*int(p > 4)),
                swapped=mix(x, y, 8-p), random=np.zeros_like(x),
                **{k: scores[k] for k in ("train", "visibility", "turn", "norm")})


def analyze_row(scores: dict, errors: dict, pool: int) -> dict:
    grid, sensitivity, budgets = {}, {}, {}
    draws = np.asarray(permutations(pool))
    samples = {n: [scores[k][:, draws[:, :n]].mean(-1).T for k in ("fixed", "varied")]
               for n in BUDGETS}
    for p in range(9):
        target = mix(errors["fixed"], errors["varied"], p)
        rules = policies(scores, p)
        grid[p] = {key: measure(score, target) for key, score in rules.items()}
        if p not in GRID:
            continue
        sensitivity[p] = {}
        for offset in (1, 2):
            perturbed = [mix(rules["original"], rules["redirected"], min(8, max(0, p+s)))
                         for s in (-offset, offset)]
            sensitivity[p][offset] = measure(np.stack(perturbed), target)
        budgets[p] = {n: {"weighted": measure(mix(x, y, p), target),
                          "equal": measure(mix(x, y, 4), target)}
                      for n, (x, y) in samples.items()}
    return dict(grid=grid, main=average([grid[p] for p in GRID]),
                sensitivity=average(list(sensitivity.values())), budget=average(list(budgets.values())))


def read_rows(root: Path) -> dict:
    def load(name):
        with (root / f"{name}.jsonl").open() as stream:
            return [json.loads(line) for line in stream]

    result = {}
    expected = [(p, o) for p in CHANGED for o in ORDERS]
    for key, pred, actual in zip(expected, load("predictions"), load("outcomes"), strict=True):
        pool, order = key
        for row in (pred, actual):
            if (row["pool"], tuple(row["order"])) != key:
                raise ValueError("misaligned pool or order")
        arms = np.asarray(assignments(pool)).reshape(-1, 4, 4)[:, order]
        if not np.array_equal(pred["arms"], arms):
            raise ValueError("unexpected assignment")
        scores = {k: np.asarray(v) for k, v in pred["scores"].items()}
        errors = {k: np.asarray(v) for k, v in actual["errors"].items()}
        for name, arr in scores.items():
            shape = (2*N_PAIRS, 16) if name in ("fixed", "varied") else (2*N_PAIRS,)
            if arr.shape != shape:
                raise ValueError("wrong score shape")
        if any(a.shape != (2*N_PAIRS,) for a in errors.values()):
            raise ValueError("wrong error shape")
        result[key] = analyze_row(scores, errors, pool)
    return result


def summarize(root: Path) -> dict:
    rows = read_rows(root)
    pools = {p: average([rows[p, o] for o in ORDERS]) for p in CHANGED}
    summary = average(list(pools.values()))
    main = summary["main"]
    effects = {p: {k: r["main"]["equal"][k] - r["main"]["weighted"][k]
                   for k in ("pair", "eight")} for p, r in pools.items()}
    omit = {p: average([effects[q] for q in CHANGED if q//2 != p//2]) for p in CHANGED[::2]}
    gain = average(list(effects.values()))
    passed = (gain["pair"] > 1e-4 and sum(row["pair"] > 0 for row in effects.values()) >= 5
              and min(row["pair"] for row in omit.values()) > 0
              and all(main["weighted"]["pair"] < main[key]["pair"]
                      for key in ("train", "visibility", "turn")))
    sufficient = [n for n, r in summary["budget"].items()
                  if r["weighted"]["pair"] <= main["weighted"]["pair"] + 1e-4
                  and r["weighted"]["pair"] < r["equal"]["pair"]]
    return dict(**summary, effects=effects, gain=gain, omit=omit, passed=passed,
                min_budget=min(sufficient, default=None),
                pool_budget={p: r["budget"] for p, r in pools.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root), allow_nan=False, indent=2))
