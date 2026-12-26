"""Paired uncertainty for LDS and targeted removal on independent schedule panels."""

import numpy as np

from .ensemble import METHODS
from .tda_metrics import BOOTSTRAPS, lds, ranks

DRAWS = 2000
SCHEDULE_SEED = 9400


def standardized_ranks(values: np.ndarray) -> np.ndarray:
    """Center and normalize subset ranks within each (draw, query), with midranks."""
    if values.ndim != 3 or not np.isfinite(values).all():
        raise ValueError("expected draw by subset by query")
    ids = values.argsort(axis=1)
    sorted_x = np.take_along_axis(values, ids, axis=1)
    tied = np.any(np.diff(sorted_x, axis=1) == 0, axis=(1, 2))
    result = np.empty_like(values, dtype=float)
    np.put_along_axis(result, ids, np.arange(1, values.shape[1]+1)[None, :, None], axis=1)
    for i in np.flatnonzero(tied):
        result[i] = ranks(values[i])
    result -= result.mean(1, keepdims=True)
    length = np.linalg.norm(result, axis=1, keepdims=True)
    if np.any(length == 0):
        raise ValueError("constant subset ranking")
    return result / length


def weights(n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    ids = rng.integers(n, size=(draws, n))
    counts = np.zeros((draws, n))
    np.add.at(counts, (np.arange(draws)[:, None], ids), 1)
    return counts / n


def average_panels(w: np.ndarray, panels: np.ndarray) -> np.ndarray:
    return (w @ panels.reshape(len(panels), -1)).reshape(len(w), *panels.shape[1:])


def correlations(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Inputs are unit-length rank vectors along the subset axis."""
    return (x*y).sum(1).mean(1)


def schedule_bootstrap(sums: dict, banks: np.ndarray, targeted: dict,
                       draws: int = DRAWS) -> tuple[dict, dict]:
    """Resample scoring and evaluation schedules independently but pair all methods."""
    rng = np.random.default_rng(SCHEDULE_SEED)
    score_w = weights(len(sums[METHODS[0]]), draws, rng)
    eval_w = weights(len(banks), draws, rng)
    qld_samples = {k: eval_w @ v.mean(1) for k, v in targeted.items()}
    singles = {m: standardized_ranks(sums[m]) for m in METHODS}
    samples = {m+s: np.empty(draws) for m in METHODS for s in ("", "_wrong", "_single")}
    for start in range(0, draws, 32):
        block = slice(start, start+32)
        target = standardized_ranks(average_panels(eval_w[block], banks))
        for m in METHODS:
            pred = standardized_ranks(average_panels(score_w[block], sums[m]))
            samples[m][block] = correlations(pred, target)
            samples[m+"_wrong"][block] = correlations(np.roll(pred, -1, 2), target)
            # Mean single-scorer LDS averages normalized ranks, after individual ranking.
            single = average_panels(score_w[block], singles[m])
            samples[m+"_single"][block] = correlations(single, target)
    return samples, qld_samples


def conditional_bootstrap(sums: dict, banks: np.ndarray, targeted: dict) -> tuple[dict, dict]:
    """Bergson fixed-rank row bootstrap and query bootstrap conditional on schedules."""
    target = banks.mean(0)
    samples = {}

    def bootstrap(x):
        return lds(x, target, return_samples=True)["samples"]

    for m in METHODS:
        prediction = sums[m].mean(0)
        samples[m] = bootstrap(prediction)
        samples[m+"_wrong"] = bootstrap(np.roll(prediction, -1, 1))
        samples[m+"_single"] = np.mean([bootstrap(x) for x in sums[m]], axis=0)
    w = weights(target.shape[1], BOOTSTRAPS, np.random.default_rng(0))
    return samples, {k: w @ v.mean(0) for k, v in targeted.items()}


def intervals(estimate: float, conditional: np.ndarray, schedules: np.ndarray) -> dict:
    def ci(values):
        return np.quantile(values, [.025, .975]).tolist()
    return dict(estimate=float(estimate), conditional=ci(conditional), schedules=ci(schedules))


def positive(contrast: dict) -> bool:
    return all(contrast[name][0] > 0 for name in ("conditional", "schedules"))
