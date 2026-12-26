"""Recompute frozen Ω endpoints and paired camera checks from archived NumPy arrays."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .stage1_report import resample, summarize


def _verify(path: Path, expected: str):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"changed archive file {path.name}")


def _pair(values: np.ndarray, draws: np.ndarray) -> dict:
    """First axis is layout, second is intact or swapped. Preserve the pairing."""
    intact, swapped = values.astype(float).reshape(len(values), 2, -1).mean(-1).T
    return dict(intact=summarize(intact, draws), swap=summarize(swapped, draws),
                difference=summarize(intact-swapped, draws))


def camera_stats(errors: np.ndarray, moving: bool, draws: np.ndarray) -> dict:
    """Errors are [layout, appearance, condition, support, (rotation, direction, identity)]."""
    rotation, direction, identity = np.moveaxis(errors, -1, 0)
    if not np.isfinite(rotation).all() or not np.isfinite(identity).all():
        raise ValueError("missing rotation")
    np.testing.assert_array_equal(identity[:, 0], identity[:, 1])
    rotation_pass = rotation <= 2
    success = rotation_pass.copy()
    stats = dict(rotation=_pair(rotation, draws), rotation_pass=_pair(rotation_pass, draws),
                 identity_error=float(identity.mean()),
                 identity_pass=float((identity <= 2).mean()))
    if moving:
        valid = np.isfinite(direction)
        direction_pass = valid & (direction <= 15)
        success &= direction_pass
        failures = {"rotation_only": ~rotation_pass & direction_pass,
                    "direction_only": rotation_pass & ~direction_pass,
                    "both": ~rotation_pass & ~direction_pass}
        stats["failures"] = {k: v.sum(axis=(0, 2, 3)).tolist() for k, v in failures.items()}
        stats.update(direction_pass=_pair(direction_pass, draws),
                     undefined=(~valid).sum(axis=(0, 2, 3)).tolist(),
                     direction_median=[float(np.median(d[np.isfinite(d)]))
                                       if np.isfinite(d).any() else None
                                       for d in np.moveaxis(direction, 1, 0)])
    elif not np.isnan(direction).all():
        raise ValueError("defined direction for zero travel")
    return dict(**stats, success=_pair(success, draws), attempts=int(success[:, 0].size),
                passed=success.sum(axis=(0, 2, 3)).tolist())


def replay(folder: Path) -> dict:
    saved = json.loads((folder/"summary.json").read_text())
    bank = folder.parent/saved["source"]
    _verify(bank/"design.json", saved["cache"])
    _verify(folder/"diagnostic.npz", saved["measurements"])
    design = json.loads((bank/"design.json").read_text())
    _verify(bank/"controls.npz", design["controls"])
    names = ["rgb", *design["layers"]]
    if (saved["checkpoint"] != design["checkpoint"] or saved["layers"] != names or
            saved["modes"] != ["intact", "swap"] or saved["metrics"] != design["metrics"] or
            saved["bins"] != design["bins"]):
        raise ValueError("unexpected checkpoint or scoring schema")
    ids = np.array(design["scenes"])
    conditions = np.array(design["conditions"])
    n, k = len(ids), len(conditions)
    expected = [(s, *condition) for s in ids for condition in conditions]
    if expected != [(x["seed"], x["baseline"], x["turn"]) for x in design["files"]]:
        raise ValueError("mismatched pairing")
    with np.load(folder/"diagnostic.npz") as z, np.load(bank/"controls.npz") as control:
        counts, totals, errors = z["counts"], z["totals"], z["errors"]
        np.testing.assert_array_equal(counts, control["counts"])
        np.testing.assert_array_equal(totals[:, 0], control["rgb"].reshape(2*n*k, 3, 4))
    if totals.shape != (2*n*k, len(names), 3, 4) or errors.shape != (2*n*k, 3, 3):
        raise ValueError("incomplete observations")
    if not np.isfinite(totals).all():
        raise ValueError("nonfinite retrieval statistics")
    # Group clips using manifest identities independently of the runner's reshape.
    scene_ids = np.array([x["seed"] for x in design["files"]])
    observations = np.stack((totals[::2], totals[1::2]), axis=1)
    values = np.stack([observations[scene_ids == s].sum(0) /
                       counts[scene_ids == s].sum(0)[:, None] for s in ids])
    np.testing.assert_allclose(values.mean(0), saved["retrieval"], rtol=1e-7, atol=1e-8)
    draws = resample(ids % 2)
    far = values[..., design["bins"].index("one_eighth"), design["metrics"].index("top1")]
    layers = {name: _pair(far[:, :, i], draws) for i, name in enumerate(names)}
    if layers["cross23"]["difference"] != saved["primary_gap"]:
        raise ValueError("primary gap mismatch")

    camera = errors.reshape(n, k, 2, 3, 3).swapaxes(1, 2)
    baseline = conditions[:, 0]
    masks = dict(mixed=baseline > 0, pure_rotation=baseline == 0,
                 narrow=baseline == .16, wide=baseline == .72)
    groups = {name: camera_stats(camera[:, :, mask], name != "pure_rotation", draws)
              for name, mask in masks.items()}
    for group in ("mixed", "pure_rotation"):
        for i, mode in enumerate(saved["modes"]):
            original = saved["poses"][group+"_"+mode]
            for metric in ("rotation", "success"):
                for stat, value in original[metric].items():
                    np.testing.assert_allclose(groups[group][metric][mode][stat], value, atol=1e-10)
            if group == "mixed":
                for metric in ("undefined", "direction_median"):
                    if groups[group][metric][i] != original[metric]:
                        raise ValueError("direction summary mismatch")
    # Exploratory condition counts. Some clips have no large shifts.
    strata = []
    for i, (b, turn) in enumerate(conditions):
        rotation, direction, _ = np.moveaxis(camera[:, :, i], -1, 0)
        passed = rotation <= 2
        row = dict(baseline=b, turn=turn, far_queries=int(counts[i::k, -1].sum()),
                   attempts=int(passed[:, 0].size), rotation_pass=passed.sum((0, 2)).tolist())
        if b > 0:
            aligned = np.isfinite(direction) & (direction <= 15)
            row["direction_pass"] = aligned.sum((0, 2)).tolist()
            passed &= aligned
        row["passed"] = passed.sum((0, 2)).tolist()
        strata.append(row)
    return dict(layouts=n, modes=saved["modes"], counts=counts.sum(0).tolist(),
                far_top1=layers, camera=groups, conditions=strata)


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2, allow_nan=False))
