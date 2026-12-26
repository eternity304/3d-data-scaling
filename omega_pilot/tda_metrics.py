"""Query-wise LDS and proponent removal metrics. Higher means more helpful."""

import numpy as np

BOOTSTRAPS = 10_000


def ranks(x: np.ndarray) -> np.ndarray:
    """Midranks down each query column, using one-based ranks."""
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("expected finite subset by query matrix")
    ranked = np.empty(x.shape, dtype=float)
    for i, col in enumerate(x.T):
        _, inverse, counts = np.unique(col, return_inverse=True, return_counts=True)
        ranked[:, i] = (np.cumsum(counts) - (counts-1)/2)[inverse]
    return ranked


def lds(predicted: np.ndarray, measured: np.ndarray, draws: int = BOOTSTRAPS, *,
        return_samples: bool = False) -> dict:
    """Mean query Spearman. Follow Bergson's bootstrap of precomputed rank rows."""
    if predicted.shape != measured.shape:
        raise ValueError("incompatible banks")
    a, b = ranks(predicted), ranks(measured)
    n = len(a)
    if n < 2 or a.shape[1] == 0 or np.any(a.std(0) == 0) or np.any(b.std(0) == 0):
        raise ValueError("undefined rank correlation")
    a -= a.mean(0)
    b -= b.mean(0)
    per_query = (a*b).sum(0) / np.sqrt((a*a).sum(0)*(b*b).sum(0))
    result = dict(lds=float(per_query.mean()), per_query=per_query.tolist())
    if draws:
        # Counts give the same resampled correlations without a 3-D gather.
        indices = np.random.default_rng(0).integers(n, size=(draws, n))
        weights = np.zeros((draws, n))
        np.add.at(weights, (np.arange(draws)[:, None], indices), 1)
        x, y = weights @ a, weights @ b
        dx = weights @ (a*a) - x*x/n
        dy = weights @ (b*b) - y*y/n
        if np.any(dx <= 0) or np.any(dy <= 0):
            raise ValueError("constant bootstrap sample")
        corr = (weights @ (a*b) - x*y/n) / np.sqrt(dx*dy)
        samples = corr.mean(1)
        result["ci95"] = np.quantile(samples, [.025, .975]).tolist()
        if return_samples:
            result["samples"] = samples
    return result


def qld(changes: np.ndarray, draws: int = BOOTSTRAPS) -> dict:
    """Top-removal loss minus intact loss. Report random-removal cost separately."""
    if changes.ndim != 1 or not len(changes) or not np.isfinite(changes).all():
        raise ValueError("expected finite change per query")
    result = dict(qld=float(changes.mean()), per_query=changes.tolist())
    if draws:
        samples = np.random.default_rng(0).choice(changes, size=(draws, len(changes)))
        result["ci95"] = np.quantile(samples.mean(1), [.025, .975]).tolist()
    return result
