"""Preregistered motion contrast and paired uncertainty for the transfer design."""

import numpy as np

from .tda_metrics import lds
from .transfer_design import CHECK, EVAL, MASKS, METHODS, QUERY, SCORE, STRATA, design
from .transfer_metrics import QUERIES, evaluate, predict


def competence(losses: dict) -> dict:
    """Each entry holds run × check layout × motion anchor-point errors."""
    names = ("intact", "repeat", "redundant", "mismatch")
    shape = (len(SCORE+EVAL), len(CHECK), 2*len(STRATA))
    if set(losses) != set(names) or any(
            a.shape != shape or not np.isfinite(a).all() or (a < 0).any() for a in losses.values()):
        raise ValueError("expected complete paired check losses")
    means = {key: a.mean((1, 2)) for key, a in losses.items()}
    advantage = (losses["repeat"]-losses["intact"]).mean((0, 2))
    rng = np.random.default_rng(863501)
    draws = rng.choice(advantage, (5000, len(CHECK))).mean(1)
    ci = np.quantile(draws, [.025, .975])
    passed = ((means["repeat"] > 0).all()
              and (means["intact"] <= .95*means["repeat"]).all()
              and (means["intact"] < means["mismatch"]).all() and ci[0] > 0)
    return dict(passed=bool(passed), advantage_ci=ci.tolist(),
                by_run={k: v.tolist() for k, v in means.items()})


def dose() -> np.ndarray:
    """Negative for removing reinforcing clips, positive for adding them."""
    plan = design()
    signs = np.array([t["arm"] for t in plan["train"]])
    return -signs[np.array(plan["masks"])].sum(axis=1)


def slope(delta: np.ndarray) -> np.ndarray:
    """Paired query contrast regressed on net added reinforcing slots."""
    if delta.shape[-2:] != (MASKS, QUERIES) or not np.isfinite(delta).all():
        raise ValueError("expected mask × query contrasts")
    diff = (delta[..., 1::2]-delta[..., ::2]).mean(axis=-1)
    x = dose()
    x = x - x.mean()
    return (diff @ x)/(x @ x)


def replacement_screen(scores: dict, observed: dict, draws: int = 2000) -> dict:
    """Fixed-bank intervals. Supply per-run loss changes relative to intact."""
    main = evaluate(scores, observed, "replace")
    forecasts = {m: predict(np.stack([scores[m][s] for s in SCORE]), "replace") for m in METHODS}
    target = np.stack([observed[s] for s in EVAL])
    slopes = slope(target)
    rng = np.random.default_rng(863502)
    panels = np.arange(QUERIES).reshape(len(QUERY), -1)
    samples = []
    for _ in range(draws):
        columns = panels[rng.integers(len(QUERY), size=len(QUERY))].ravel()
        scorers = rng.integers(len(SCORE), size=len(SCORE))
        evaluators = rng.integers(len(EVAL), size=len(EVAL))
        y = target[evaluators].mean(0)[:, columns]
        pred = {m: a[scorers].mean(0) for m, a in forecasts.items()}
        pred["shifted"] = np.roll(pred["tracin"], panels.shape[1], axis=1)
        rho = {m: lds(a[:, columns], y, draws=0)["lds"] for m, a in pred.items()}
        samples.append([slope(y), *(rho["tracin"]-rho[m] for m in ("cosine", "geometry", "shifted"))])
    intervals = np.quantile(samples, [.025, .975], axis=0).T
    test = main["tracin"]["transfer"]
    return dict(metrics=main, slopes=slopes.tolist(), mean_slope=float(slopes.mean()),
                intervals=dict(zip(("slope", "vs_cosine", "vs_geometry", "vs_shifted"),
                                   intervals.tolist(), strict=True)),
                motion_pass=bool(intervals[0, 1] < 0 and (slopes < 0).sum() >= 7),
                attribution_pass=bool(min(test["lds"], test["balanced_lds"], test["qld_lift"]) > 0
                                      and (intervals[1:, 0] > 0).all()))
