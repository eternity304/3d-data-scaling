"""Score sealed predictions against paired loss changes on a fixed intervention bank."""

import numpy as np

from .tda_metrics import lds
from .transfer_design import EVAL, MASKS, METHODS, N, QUERY, SCORE, STRATA, design

QUERIES = len(QUERY)*len(STRATA)*2


def geometry(train, query):
    """RBF similarity on signed alignment, parallax, visibility and flow magnitude."""
    a, b = np.asarray(train, dtype=float), np.asarray(query, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 4 or b.shape[1] != 4:
        raise ValueError("expected four descriptors per clip")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("missing geometry")
    delta = (a[:, None]-b[None, :])/np.maximum(a.std(axis=0), 1e-8)
    return np.exp(-.5*np.square(delta).mean(axis=-1))


def predict(scores: np.ndarray, kind: str) -> np.ndarray:
    """Base utility minus replacement utility predicts intervened minus intact loss."""
    if scores.ndim != 4 or scores.shape[1:3] != (N, 2) or not np.isfinite(scores).all():
        raise ValueError("expected run by slot by variant by query")
    if kind not in ("remove", "replace"):
        raise ValueError("unknown intervention")
    slot = scores[:, :, 0]
    if kind == "replace":
        slot = slot - scores[:, :, 1]
    return slot[:, np.asarray(design()["masks"])].sum(axis=2)


def comparison(pred: np.ndarray, delta: np.ndarray) -> dict:
    """QLD here selects the highest predicted loss increase among the 32 masks."""
    plan = design()
    signs = np.array([t["arm"] for t in plan["train"]])
    balanced = signs[np.array(plan["masks"])].sum(axis=1) == 0
    top = pred.argmax(axis=0)
    by_query = delta[top, np.arange(len(top))]
    return dict(lds=lds(pred, delta, draws=0)["lds"],
                balanced_lds=lds(pred[balanced], delta[balanced], draws=0)["lds"],
                qld_lift=float((by_query-delta.mean(axis=0)).mean()),
                shifted=lds(np.roll(pred, 2*len(STRATA), axis=1), delta, draws=0)["lds"])


def evaluate(scores: dict, observed: dict, kind: str) -> dict:
    """Require all seeds, even for the nominally seed-independent geometry scorer."""
    runs = SCORE+EVAL
    if set(scores) != set(METHODS) or set(observed) != set(runs):
        raise ValueError("incomplete methods or outcomes")
    delta = np.stack([observed[s] for s in runs])
    if delta.shape != (len(runs), MASKS, QUERIES) or not np.isfinite(delta).all():
        raise ValueError("invalid loss differences")
    result = {}
    for method in METHODS:
        if set(scores[method]) != set(SCORE):
            raise ValueError("missing scorer or evaluation leakage")
        pred = predict(np.stack([scores[method][s] for s in SCORE]), kind)
        if pred.shape[2] != delta.shape[2]:
            raise ValueError("different query banks")
        target = delta[len(SCORE):]
        mean = pred.mean(axis=0)
        result[method] = dict(
            within=[comparison(p, d) for p, d in zip(pred, delta[:len(SCORE)], strict=True)],
            transfer=comparison(mean, target.mean(axis=0)),
            by_run=[comparison(mean, d) for d in target])
    return result
