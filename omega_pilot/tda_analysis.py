"""Analyze the frozen bank without access to the model or feature cache."""

import argparse
import json
from pathlib import Path

import numpy as np

from .tda_design import BANK, METHODS, QUERIES, SEEDS, order, proponents, removals, split
from .tda_metrics import lds, qld


def paired(samples: np.ndarray, changes: np.ndarray) -> dict:
    return dict(estimate=float(changes.mean()), ci95=np.quantile(samples, [.025, .975]).tolist())


def analyze_seed(scores: dict, removed: np.ndarray, outcome: dict) -> dict:
    bank = np.asarray(outcome["bank"])
    if bank.shape != (BANK, QUERIES) or not np.isfinite(bank).all():
        raise ValueError("malformed random deletion bank")
    results, bootstrap, targeted = {}, {}, {}
    for name in METHODS:
        summed = scores[name][removed].sum(axis=1)
        stat = lds(summed, bank, return_samples=True)
        bootstrap[name] = stat.pop("samples")
        targeted[name] = np.asarray(outcome["targeted"][name])
        if targeted[name].shape != (QUERIES,):
            raise ValueError("malformed targeted deletion results")
        results[name] = dict(lds=stat, qld=qld(targeted[name]))

    # All LDS calls resample identical subset rows with the same RNG seed.
    contrasts = {}
    base = "trajectory"
    targeted["random"] = bank.mean(axis=0)
    for key in (*METHODS[1:], "random"):
        delta = qld(targeted[base]-targeted[key])
        contrasts[key] = dict(qld=dict(estimate=delta["qld"], ci95=delta["ci95"]))
        if key != "random":
            changes = (np.asarray(results[base]["lds"]["per_query"])
                       - np.asarray(results[key]["lds"]["per_query"]))
            contrasts[key]["lds"] = paired(bootstrap[base]-bootstrap[key], changes)

    passed = all(contrasts[k]["lds"]["ci95"][0] > 0 for k in ("dot", "wrong_query"))
    passed &= all(contrasts[k]["qld"]["ci95"][0] > 0 for k in ("random", "wrong_query"))
    return dict(methods=results, trajectory_minus=contrasts, passes=passed,
                random=qld(targeted["random"]), mean_intact_loss=float(np.mean(outcome["intact"])))


def summarize(path: Path) -> dict:
    def read(name):
        return json.loads((path/name).read_text())

    design, top = read("design.json"), read("top.json")
    for name, expected in zip(("train", "query"), split(), strict=True):
        np.testing.assert_array_equal(design[name], expected)
    removed = np.asarray(design["removed"])
    np.testing.assert_array_equal(removed, removals())
    with np.load(path / "scores.npz", allow_pickle=False) as f:
        scores = {k: f[k] for k in METHODS}
    for name in METHODS:
        np.testing.assert_array_equal(proponents(scores[name]), top[name])
    np.testing.assert_array_equal(scores["wrong_query"], np.roll(scores["trajectory"], -1, axis=1))
    results = {}
    for seed in SEEDS:
        np.testing.assert_array_equal(design["orders"][str(seed)], order(seed))
        results[seed] = analyze_seed(scores, removed, read(f"seed-{seed}.json"))
    return dict(seeds=results, generalization_pass=results[SEEDS[1]]["passes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.path), allow_nan=False, indent=2))
