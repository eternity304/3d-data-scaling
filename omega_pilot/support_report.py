"""Replay the frozen proxy decision with paired, layout-level uncertainty."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .support_panel import CONTROLS, LAYOUTS, SOURCES, WIDTH, checkpoints
from .transfer_design import STRATA

FAMILIES = ("layouts-200", "layouts-2000", "random", "balanced", "fixed", "diverse")


def summarize(group: np.ndarray, seeds: list[int], draws: np.ndarray,
              metrics: tuple[str, ...] = ("point", "depth", "focal")) -> dict:
    """Input axes are checkpoint, intervention, layout, motion and metric."""
    if not metrics or metrics[0] != "point" or len(set(metrics)) != len(metrics):
        raise ValueError("expected distinct metrics with point error first")
    if group.shape != (len(seeds), len(CONTROLS), len(LAYOUTS), WIDTH, len(metrics)) or not seeds:
        raise ValueError("invalid panel dimensions")
    if not np.isfinite(group).all() or (group < 0).any():
        raise ValueError("invalid loss")
    layout = group.astype(float).mean(axis=3)
    mean = layout.mean(axis=2)
    mean_point = mean[:, :, 0]
    if (mean_point[:, 1:] <= 0).any():
        raise ValueError("undefined control gain")
    paired, passes = {}, np.ones(len(seeds), dtype=bool)
    for j, name in enumerate(CONTROLS[1:], start=1):
        delta = (layout[:, j, :, 0]-layout[:, 0, :, 0]).mean(axis=0)
        ci = np.quantile(delta[draws].mean(axis=1), [.025, .975])
        base = mean_point[:, j]
        pct = 100*(base-mean_point[:, 0])/base
        paired[name] = dict(gain=float(delta.mean()), gain_ci=ci.tolist(),
                            percent=float(100*delta.mean()/base.mean()),
                            per_seed_pct=pct.tolist(), layouts_better=int((delta > 0).sum()))
        if name == "repeat":
            passes &= mean_point[:, 0] <= .95*base
        elif name in ("redundant", "mismatch"):
            passes &= mean_point[:, 0] < base
    bounds = all(paired[k]["gain_ci"][0] > 0 for k in ("repeat", "redundant"))
    return dict(seeds=seeds, per_seed_pass=passes.tolist(), passed=bool(passes.all() and bounds),
                errors={name: dict(zip(metrics, v.tolist(), strict=True))
                        for name, v in zip(CONTROLS, mean.mean(axis=0), strict=True)},
                per_seed_points=mean_point.tolist(), paired=paired)


def report(root: Path, source: Path = SOURCES) -> dict:
    meta = json.loads((root/"manifest.json").read_text())
    expected = checkpoints(source)
    if (meta["states"] != expected or meta["layouts"] != list(LAYOUTS)
            or meta["controls"] != list(CONTROLS) or meta["strata"] != [list(s) for s in STRATA]
            or meta["arms"] != [-1, 1] or meta["metrics"] != ["point", "depth", "focal"]):
        raise ValueError("incompatible checkpoint panel")
    path = root/"errors.npz"
    if sha(path) != meta["sha256"]:
        raise ValueError("changed measurements")
    with np.load(path, allow_pickle=False) as data:
        errors = data["errors"]
    if len(errors) != len(expected) or set(s["family"] for s in expected) != set(FAMILIES):
        raise ValueError("incomplete experiment")
    if not np.array_equal(errors[:, 1], np.broadcast_to(errors[:, 1, :, :1], errors[:, 1].shape)):
        raise ValueError("repeated anchors changed within a layout")
    point = errors[..., 0].astype(float).mean(axis=(2, 3))
    wins = {name: int((point[:, 0] < point[:, i]).sum()) for i, name in enumerate(CONTROLS[1:], 1)}
    draws = np.random.default_rng(880501).integers(len(LAYOUTS), size=(5000, len(LAYOUTS)))
    result = {}
    for family in FAMILIES:
        indices = sorted((i for i, s in enumerate(expected) if s["family"] == family),
                         key=lambda i: expected[i]["seed"])
        seeds = [expected[i]["seed"] for i in indices]
        result[family] = summarize(errors[indices], seeds, draws)
    return dict(job=meta["job"], groups=result, wins=wins,
                candidates=[k for k, v in result.items() if v["passed"]])


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False, indent=2))
