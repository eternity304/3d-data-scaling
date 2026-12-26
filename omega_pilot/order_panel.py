"""Variance and rank stability for a fixed, crossed panel of removal experiments."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .bergson_check import bank
from .tda_design import BANK, QUERIES, REPEAT_SEEDS, SEEDS, order, removals, split
from .tda_metrics import lds

HELD_OUT = (SEEDS[1], *REPEAT_SEEDS)


def archive(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read recorded data, verifying that IDs and schedules match the design."""
    original, repeat = path / "original", path / "repeat"
    design = json.loads((original / "design.json").read_text())
    orders = {**design["orders"], **json.loads((repeat / "orders.json").read_text())}
    removed = np.asarray(design["removed"])
    np.testing.assert_array_equal(removed, removals())
    for key, expected in zip(("train", "query"), split(), strict=True):
        np.testing.assert_array_equal(design[key], expected)
    schedules, panels = [], []
    for seed in (*SEEDS, *REPEAT_SEEDS):
        schedule = np.asarray(orders[str(seed)])
        np.testing.assert_array_equal(schedule, order(seed))
        row = (original if seed in SEEDS else repeat) / f"seed-{seed}.json"
        panel = np.asarray(json.loads(row.read_text())["bank"])
        if panel.shape != (BANK, QUERIES) or not np.isfinite(panel).all():
            raise ValueError("invalid bank")
        panels.append(panel)
        schedules.append(schedule)
    return np.stack(panels), np.stack(schedules), removed


def centered(panel: np.ndarray) -> np.ndarray:
    """Remove a shared order shift separately for each query."""
    return panel - panel.mean(1, keepdims=True)


def interaction(panel: np.ndarray) -> np.ndarray:
    residual = centered(panel)
    return residual - residual.mean(0, keepdims=True)


def components(panel: np.ndarray) -> dict:
    """Decompose subset-centered variation using independent whole schedules."""
    if panel.ndim != 3 or min(panel.shape[:2]) < 2 or not np.isfinite(panel).all():
        raise ValueError("expected finite order by subset by query data")
    z = centered(panel)
    total = np.mean(z**2, axis=(0, 1))
    if np.any(total <= 0):
        raise ValueError("no subset variation")
    signal = np.mean([np.mean(z[i]*z[j], axis=0)
                      for i, j in combinations(range(len(z)), 2)], axis=0)
    noise = total - signal
    # Independent identity: variance over orders of centered vectors.
    np.testing.assert_allclose(noise, z.var(0, ddof=1).mean(0), atol=1e-25, rtol=1e-9)
    shift = panel.mean(1).var(0, ddof=1)
    mean_noise = float(noise.mean()/len(panel))
    observed_mean_square = float((z.mean(0)**2).mean())
    return dict(single_mean_square=float(total.mean()), signal=float(signal.mean()),
                order_variance=float(noise.mean()), shift_variance=float(shift.mean()),
                mean_noise=mean_noise, observed_mean_square=observed_mean_square,
                signal_share=float(signal.mean()/total.mean()),
                query_median_share=float(np.median(signal/total)),
                nonpositive_queries=int(np.sum(signal <= 0)),
                per_query_share=(signal/total).tolist())


def stability(panel: np.ndarray, ids: tuple[int, ...]) -> dict:
    if len(ids) != len(panel):
        raise ValueError("schedule labels do not match bank")
    result = components(panel)
    pairs = list(combinations(range(len(ids)), 2))
    agreement = {f"{ids[i]}-{ids[j]}": lds(panel[i], panel[j], 0)["lds"] for i, j in pairs}
    result.update(pair_lds=agreement, mean_pair_lds=float(np.mean(list(agreement.values()))))
    if len(ids) > 2:
        result["omit"] = {str(seed): components(np.delete(panel, i, axis=0))["signal_share"]
                          for i, seed in enumerate(ids)}
    if len(ids) >= 4:
        disjoint = [lds(panel[list(a)].mean(0), panel[list(b)].mean(0), 0)["lds"]
                    for a, b in combinations(pairs, 2) if set(a).isdisjoint(b)]
        result["two_order_lds"] = dict(mean=float(np.mean(disjoint)), low=min(disjoint),
                                       high=max(disjoint), comparisons=len(disjoint))
    return result


def public_panel(root: Path, manifest: Path) -> np.ndarray:
    hashes = json.loads(manifest.read_text())["sha256"]
    values = []
    for name in ("bank/validation.csv", "magic_seed43/validation.csv"):
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("public file mismatch")
        values.append(bank(path)[0])
    return np.stack(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--bergson", type=Path)
    args = parser.parse_args()
    outcomes, _, _ = archive(args.archive)
    results = dict(omega=stability(outcomes[1:], HELD_OUT))
    if args.bergson:
        manifest = args.archive.parent / "bergson-reference.json"
        results["gpt2"] = stability(public_panel(args.bergson, manifest), SEEDS)
    print(json.dumps(results, indent=2, allow_nan=False))
