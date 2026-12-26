"""Exploratory overlap of geometry across signs. No model outcomes are used."""

import json
import sys
from pathlib import Path

import numpy as np

from .factor_gate import load_bank
from .factor_panel import CONDITIONS, PATCH, SEEDS, SIZE


def support(bank):
    """Count positive-turn pairs with at least one comparable negative-turn observation."""
    g = bank["geometry"].reshape(len(SEEDS), len(CONDITIONS), 3, 3)
    b, mag, sign, f = np.asarray(CONDITIONS).T
    axis = np.asarray(SEEDS) % 2
    rows = []
    for i in np.flatnonzero((b > 0) & (sign > 0)):
        j, = np.flatnonzero((b == b[i]) & (mag == mag[i]) & (f == f[i]) & (sign < 0))
        # Match support step exactly, with other layouts allowed on the same travel axis.
        diff = np.abs(g[:, None, i, :, :2]-g[None, :, j, :, :2])
        comparable = axis[:, None, None] == axis[None, :, None]
        row = dict(positive_condition=CONDITIONS[i], attempts=len(SEEDS)*3)
        for tolerance in (5, 10, 20):
            match = comparable & (diff[..., 0] <= (SIZE//PATCH)**2*tolerance/100) & (diff[..., 1] <= tolerance)
            row[str(tolerance)] = int(match.any(axis=1).sum())
        rows.append(row)
    means = [g[:, (b > 0) & (sign == s)].mean((0, 1, 2)).tolist() for s in (-1, 1)]
    return dict(negative=means[0], positive=means[1], rows=rows,
                counts={k: sum(r[k] for r in rows) for k in ("attempts", "5", "10", "20")})


if __name__ == "__main__":
    print(json.dumps(support(load_bank(Path(sys.argv[1]))), indent=2))
