"""Offline scene-paired summaries for the frozen geometry experiment."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

STATES = (0, 100, 500, 900, 1000)
SHAPE = (32, 2, 2, 2, 2, 2)


def resample(axis: np.ndarray, draws=5000) -> np.ndarray:
    rng = np.random.default_rng(750901)
    groups = [np.flatnonzero(axis == a) for a in (0, 1)]
    return np.column_stack([rng.choice(g, (draws, len(g))) for g in groups])


def summarize(x: np.ndarray, indices: np.ndarray) -> dict:
    per_scene = x.reshape(len(x), -1).mean(1)
    lo, hi = np.quantile(per_scene[indices].mean(1), [.025, .975])
    return dict(mean=float(per_scene.mean()), low=float(lo), high=float(hi))


def positive(x):
    return (1+np.sign(x))*.5


def direction(pred: np.ndarray, truth: np.ndarray, axis: int) -> dict:
    delta = np.diff(pred, axis=axis)
    expected = np.diff(truth, axis=axis)
    if (expected <= 0).any():
        raise ValueError("unexpected sign order")
    return dict(order=positive(delta), gain=delta/expected, sign=positive(pred*truth),
                magnitude=np.abs(pred)/np.abs(truth))


def consistency(contrast: np.ndarray, axes: np.ndarray) -> float:
    """Test agreement with the other layouts, separating horizontal from vertical."""
    scores = []
    for axis in (0, 1):
        c = contrast[axes == axis]
        reference = (c.sum(0)-c)/(len(c)-1)
        scores.extend(positive((c*reference).sum(-1)))
    return float(np.mean(scores))


def visibility_mask(visibility: np.ndarray) -> np.ndarray:
    if not np.array_equal(visibility[..., 0], visibility[..., 1]):
        raise ValueError("texture changed visibility")
    high = np.empty_like(visibility, dtype=bool)
    for i, j in np.ndindex(visibility.shape[1:3]):
        cell = visibility[:, i, j, :, :, 0]
        ranks = np.argsort(np.argsort(cell.ravel(), kind="stable"))
        high[:, i, j] = (ranks.reshape(cell.shape) >= cell.size//2)[..., None]
    return high


def gate(rows: list) -> bool:
    large = [r for r in rows if r["mixed"] and r["step"] == 1000 and r["size"] == 2000]
    if len(large) != 2 or len({r["seed"] for r in large}) != 2:
        raise ValueError("need both final models")
    return all(r["angle_delta"]["mean"] < 0 and
               min(r["travel_order"]["low"], r["turn_order"]["low"]) > .5 for r in large)


def report(folder: Path) -> dict:
    design = json.loads((folder/"design.json").read_text())
    path = folder/"measurements.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != design["measurements"]:
        raise ValueError("changed measurements")
    with np.load(path) as archive:
        data = {k: archive[k].astype(float) for k in archive}
    axes = data["axis"].reshape(32, -1)[:, 0]
    indices = resample(axes)
    truth = data["truth"].reshape(*SHAPE, 2)
    stationary = np.rad2deg(np.abs(truth[..., 1]))*np.mean(np.abs(design["steps"]))
    visibility = data["visibility"].reshape(SHAPE)
    high = visibility_mask(visibility)
    rows, curves = [], {}
    expected = {(n, s, step, mix) for n in (200, 2000) for s in (74001, 74002)
                for step in STATES for mix in ((True, False) if step == 1000 else (True,))}
    for i, run in enumerate(design["runs"]):
        key = (run["size"], run["seed"], run["step"], run["mixed"])
        if key not in expected:
            raise ValueError("duplicate or unknown state")
        expected.remove(key)
        raw = {k: data[k][i].reshape(SHAPE) for k in ("point", "angle", "log_depth",
                                                      "translation_rmse")}
        raw["angle_delta"] = raw["angle"]-stationary
        for k in ("texture_depth", "anchor_variation", "travel_rms", "turn_rms", "texture_rms"):
            raw[k] = data[k][i]
        row = dict(run)
        for c, name in enumerate(("travel", "turn")):
            values = direction(data[name][i].reshape(SHAPE), truth[..., c], 3+c)
            raw.update({name+"_"+k: v for k, v in values.items()})
            row[name+"_alignment"] = consistency(data[name+"_contrast"][i], axes)
        row.update({k: summarize(v, indices) for k, v in raw.items()})
        rows.append(row)
        curves[key] = raw
    if expected:
        raise ValueError("missing states")

    def paired(size, step=1000, mixed=True):
        a, b = [curves[size, seed, step, mixed] for seed in (74001, 74002)]
        return {k: (a[k]+b[k])/2 for k in a}

    groups = {}
    for size in (200, 2000):
        full = paired(size)
        isolated = paired(size, mixed=False)
        compare = {k: summarize(isolated[k]-full[k], indices) for k in full}
        by_geometry = {}
        for label, mask in [("lower", ~high), ("upper", high)]:
            by_geometry[label] = {k: float(x[mask].mean()) for k, x in
                                  dict(visibility=visibility, stationary=stationary, **{
                                      a: full[a] for a in ("angle", "angle_delta", "point",
                                                          "log_depth", "translation_rmse")}).items()}
        for j, k in np.ndindex((2, 2)):
            cell = dict(visibility=visibility, stationary=stationary, **full)
            by_geometry[f"b{j}_r{k}"] = {name: float(x[:, j, k].mean())
                                         for name, x in cell.items() if x.ndim >= 3}
        groups[str(size)] = dict(geometry=by_geometry, isolated_minus_intact=compare,
                                 final={k: summarize(v, indices) for k, v in full.items()})
    return dict(passed=gate(rows), stationary=float(stationary.mean()), models=rows, groups=groups)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
