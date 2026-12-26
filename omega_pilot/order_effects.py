"""Offline comparison of finite removal effects on the fixed panel."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .order_exposure import check, exposure
from .order_panel import HELD_OUT, archive, centered, interaction
from .regimes import configurations
from .tda_design import split
from .tda_metrics import lds


def compare(control: np.ndarray, observed: np.ndarray) -> dict:
    if control.shape != observed.shape or not np.isfinite(control).all():
        raise ValueError("misaligned or nonfinite panel")
    a, b = interaction(control), interaction(observed)
    scale = (b*b).sum()
    if scale <= 0 or (a*a).sum() <= 0:
        raise ValueError("degenerate order interaction")
    difference = float(((b-a)**2).sum()/scale)
    return dict(relative_variation=float((a*a).sum()/scale),
                alignment=float((a*b).sum()/np.sqrt((a*a).sum()*scale)),
                relative_difference=difference, recovery=1-difference)


def cancellation(full: np.ndarray, early: np.ndarray, late: np.ndarray, fixed: np.ndarray) -> dict:
    """Describe finite-panel cancellation separately from variance over orders."""
    panels = dict(full=full, early=early, late=late, fixed=fixed, feedback=full-fixed)
    means = {key: centered(arr).mean(0) for key, arr in panels.items()}
    summary = {key: dict(mean_rms=float(np.sqrt((means[key]**2).mean())),
                         interaction_rms=float(np.sqrt((interaction(arr)**2).mean())))
               for key, arr in panels.items()}
    for a, b in (("early", "late"), ("fixed", "feedback")):
        x, y = means[a], means[b]
        cosine = np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))
        summary[f"{a}_{b}"] = dict(cosine=float(cosine), lds=lds(x, y, 0)["lds"])
    return summary


def diagnose(archive_dir: Path, effects: Path) -> dict:
    actual, schedules, removed = archive(archive_dir)
    full = actual[1:]
    panels = dict(full=full)
    with np.load(effects, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["seeds"], HELD_OUT)
        for key in ("early", "late", "fixed"):
            panels[key] = f[key]
    train, _ = split()
    bases = np.array([configurations(p)[i].baseline for p, i in train])
    features = exposure(schedules[1:], removed, bases == bases.max(), True)
    results, omitted = {}, {}
    for k, values in panels.items():
        metrics = compare(values, full)
        residual = interaction(full)
        error = interaction(values) - residual
        per_query = 1 - (error**2).sum((0, 1))/(residual**2).sum((0, 1))
        metrics["query_recovery"] = np.quantile(per_query, [0, .5, 1]).tolist()
        metrics["stability"] = float(np.mean([lds(x, y, 0)["lds"]
                                               for x, y in combinations(values, 2)]))
        metrics["first_exposure_r"] = check(features, values)["epoch_correlations"][0]
        results[k] = metrics
    for i, seed in enumerate(HELD_OUT):
        ref = np.delete(full, i, 0)
        omitted[seed] = {k: compare(np.delete(v, i, 0), ref) for k, v in panels.items()}
    early_wins = sum(v["early"]["recovery"] > max(.5, v["late"]["recovery"])
                     for v in omitted.values())
    scaling = sum(v["fixed"]["relative_difference"] > .5 for v in omitted.values())
    added = compare(panels["early"]+panels["late"], full)
    direct = interaction(panels["fixed"])
    feedback = interaction(full)-direct
    return dict(metrics=results, omitted=omitted, early_wins=early_wins, scaling_wins=scaling,
                cancellation=cancellation(**panels),
                additive=added, covariance_term=float(2*(direct*feedback).sum()/(interaction(full)**2).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("effects", type=Path)
    args = parser.parse_args()
    print(json.dumps(diagnose(args.archive, args.effects), allow_nan=False, indent=2))
