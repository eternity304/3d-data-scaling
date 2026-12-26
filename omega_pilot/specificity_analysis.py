"""Paired response tests for cross-query deletion panels, using NumPy only."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .specificity import DRAWS, EVALUATION, METHODS, contrasts, design, selections

ENDPOINTS = ("scene_gain", "baseline_gain")


def read(root: Path) -> tuple[dict, dict]:
    def load(name):
        return json.loads((root/name).read_text())

    frozen = load("frozen.json")
    for name in ("means.npz", "design.json", "checks.json", "top.json"):
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != frozen[name]:
            raise ValueError(f"unexpected changes to {name}")
    plan = load("design.json")
    for key, item in json.loads(json.dumps(design())).items():
        if plan[key] != item:
            raise ValueError("unexpected assignment")
    with np.load(root / "means.npz") as avg:
        top, unique = selections(avg)
    if load("top.json") != {m: t.tolist() for m, t in top.items()}:
        raise ValueError("unexpected top selections")
    with np.load(root / "cross.npz") as data:
        np.testing.assert_array_equal(data["seeds"], EVALUATION)
        np.testing.assert_array_equal(data["removed"], unique)
        changes = data["changes"]
        if (changes.shape != (len(EVALUATION), len(unique), 64)
                or data["intact"].shape != (len(EVALUATION), 64)
                or load("complete.json")["unique"] != len(unique)):
            raise ValueError("incomplete replay")
    index = {tuple(row): i for i, row in enumerate(unique)}
    return top, {m: changes[:, [index[tuple(t)] for t in ids]] for m, ids in top.items()}


def holm(values: np.ndarray) -> np.ndarray:
    idx = np.argsort(values)
    adjusted = np.empty_like(values, dtype=float)
    adjusted[idx] = np.minimum(1, np.maximum.accumulate(values[idx]*np.arange(len(idx), 0, -1)))
    return adjusted


def permutation_stats(panel: np.ndarray, permutations: np.ndarray, signs: np.ndarray) -> dict:
    """Compute gains after assigning paired recipients to donors or swapping paths."""
    n = panel.shape[1] // 2
    mean = panel.mean(0)
    matrix = (mean[::2, ::2] + mean[1::2, 1::2]) / 2
    # Each recipient appears once. The remainder gives the other-scene control.
    diagonal = matrix[np.arange(n), permutations].mean(1)
    scene = (diagonal - matrix.mean()) * n / (n-1)
    effects = contrasts(mean[None])["baseline_gain"].reshape(n, 2).mean(1)
    return dict(scene_gain=scene, baseline_gain=signs @ effects / n)


def jackknife(panel: np.ndarray) -> dict:
    """Omit both donor and recipient views of one scene at a time."""
    mean = panel.mean(0)
    n = len(mean)//2
    rows = []
    for i in range(n):
        keep = np.arange(len(mean))//2 != i
        row = contrasts(mean[keep][:, keep][None])
        rows.append([row[key].mean() for key in ENDPOINTS])
    se = np.std(rows, axis=0, ddof=0) * np.sqrt(n-1)
    return dict(zip(ENDPOINTS, se, strict=True))


def report(root: Path) -> dict:
    top, panels = read(root)
    n = 32
    rng = np.random.default_rng(18102)
    permutations = rng.random((DRAWS, n)).argsort(axis=1)
    signs = rng.choice([-1., 1.], size=(DRAWS, n))
    order_ids = rng.integers(len(EVALUATION), size=(DRAWS, len(EVALUATION)))
    methods, tests = {}, []
    for m, values in panels.items():
        raw = contrasts(values)
        stats = permutation_stats(values, permutations, signs)
        se = jackknife(values)
        choices = top[m]
        counts = np.unique(choices, axis=0, return_counts=True)[1]
        row = dict(distinct=len(counts), most_common=int(counts.max()),
                   paired_ties=int((choices[::2] == choices[1::2]).all(1).sum()),
                   own=float(raw["own"].mean()), other_scene=float(raw["other_scene"].mean()),
                   other_baseline=float(raw["other_baseline"].mean()),
                   scene_by_baseline=raw["scene_gain"].reshape(-1, 2).mean(0).tolist())
        for key in ENDPOINTS:
            estimate = float(raw[key].mean())
            boot = raw[key].mean(1)[order_ids].mean(1)
            p = (1 + int(np.sum(stats[key] >= estimate - 1e-18))) / (1 + DRAWS)
            row[key] = dict(estimate=estimate, randomization_p=p,
                            scene_interval=[estimate-1.96*se[key], estimate+1.96*se[key]],
                            order_interval=np.quantile(boot, [.025, .975]).tolist())
            tests.append(row[key])
        methods[m] = row
    for result, p in zip(tests, holm(np.array([t["randomization_p"] for t in tests])), strict=True):
        result["adjusted_p"] = float(p)
        result["supported"] = bool(p <= .05 and result["scene_interval"][0] > 0
                                   and result["order_interval"][0] > 0)
    return methods


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
