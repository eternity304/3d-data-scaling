"""Check the camera composition signature directly in the saved removal outcomes."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np

from .order_panel import HELD_OUT, archive, interaction
from .regimes import configurations
from .tda_design import EPOCHS, split


def exposure(schedules: np.ndarray, removed: np.ndarray, wide: np.ndarray,
             wide_only: bool) -> np.ndarray:
    """Total other wide tuples in affected batches, excluding all removed examples.

    Each deleted tuple contributes once per epoch, even when two occupy one batch.
    """
    if wide.dtype != bool or wide.shape != (schedules.shape[1]*schedules.shape[2]//EPOCHS,):
        raise ValueError("one binary label per tuple required")
    if (np.diff(np.sort(removed, axis=1), axis=1) == 0).any():
        raise ValueError("duplicate deletion")
    n = len(wide)
    ordered = schedules.reshape(len(schedules), EPOCHS, n)
    if not np.all(np.sort(ordered, axis=-1) == np.arange(n)):
        raise ValueError("invalid epoch")
    batches = schedules.reshape(len(schedules), EPOCHS, -1, schedules.shape[-1])
    location = np.argsort(ordered, axis=-1)[:, :, removed] // batches.shape[-1]
    counts = wide[batches].sum(-1)
    broad = np.broadcast_to(counts[:, :, None, :], (*location.shape[:-1], counts.shape[-1]))
    affected = np.take_along_axis(broad, location, -1)
    shared = location[..., :, None] == location[..., None, :]
    removed_wide = (shared * wide[removed][:, None, :]).sum(-1)
    remaining = affected - removed_wide
    return (remaining * (wide[removed] if wide_only else 1)).sum(-1)


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Within-mask, within-schedule association after double centering."""
    a, b = interaction(x), interaction(y)
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    if denom <= 0:
        raise ValueError("undefined association")
    return float((a*b).sum()/denom)


def check(features: np.ndarray, bank: np.ndarray) -> dict:
    outcomes = bank.mean(2)
    target = features[:, 0]
    coefficients = [correlation(x, outcomes) for x in features.transpose(1, 0, 2)]
    alternate = [correlation(target[list(p)], outcomes) for p in permutations(range(len(bank)))]
    omit = {str(seed): correlation(np.delete(target, i, 0), np.delete(outcomes, i, 0))
            for i, seed in enumerate(HELD_OUT)}
    per_query = [correlation(target, y) for y in bank.transpose(2, 0, 1)]
    return dict(epoch_correlations=coefficients, omit=omit,
                query_median=float(np.median(per_query)), negative_queries=sum(v < 0 for v in per_query),
                order_permutations=len(alternate),
                at_least_as_extreme=sum(abs(v) >= abs(coefficients[0])-1e-12 for v in alternate))


def analyze(path: Path) -> dict:
    outcomes, schedules, removed = archive(path)
    train, _ = split()
    bases = np.array([configurations(p)[i].baseline for p, i in train])
    wide = bases == bases.max()
    counts = wide[schedules[1:]].sum(2)
    return dict(range_wide_per_batch=[int(counts.min()), int(counts.max())],
                all=check(exposure(schedules[1:], removed, wide, False), outcomes[1:]),
                wide=check(exposure(schedules[1:], removed, wide, True), outcomes[1:]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.path), allow_nan=False, indent=2))
