"""Exploratory paired motion responses on the fixed crossed camera grid."""

import json
import sys
from pathlib import Path

import numpy as np

from .balance_report import checked
from .fit_data import MOTIONS


def response(estimate: np.ndarray, truth: np.ndarray, partner: list[int]) -> dict:
    """Project a paired prediction difference onto the true difference."""
    if estimate.shape != truth.shape or estimate.shape[0] % len(partner):
        raise ValueError("expected complete paired grids")
    keep = np.flatnonzero(np.arange(len(partner)) < partner)

    def difference(x):
        grid = x.astype(float).reshape(len(x)//len(partner), len(partner), 3, -1)
        return grid[:, keep] - grid[:, np.array(partner)[keep]]

    delta = difference(truth)
    norm = (delta**2).sum(-1)
    if np.any(norm == 0):
        raise ValueError("expected distinct labels")
    gain = (difference(estimate)*delta).sum(-1)/norm
    per_scene = gain.mean((1, 2))
    return dict(mean_gain=float(gain.mean()), layouts_positive=int((per_scene > 0).sum()),
                layouts=len(per_scene), ordering=float(((gain > 0)+.5*(gain == 0)).mean()))


def analyze(root: Path) -> dict:
    turn = [MOTIONS.index((b, t, -a)) for b, t, a in MOTIONS]
    travel = [MOTIONS.index((b, -t, -a)) for b, t, a in MOTIONS]
    meta = json.loads((root/"training.json").read_text())
    labels = checked(root/"labels.npz", meta["files"]["labels.npz"])
    rows = {}
    for arm in meta["arms"]:
        stem = "{seed}-{width}-{objective}".format(**arm)
        predictions = checked(root/f"{stem}.npz", arm["predictions"])
        rows[stem] = {}
        for split in ("train", "texture", "novel"):
            grid = np.stack([labels[split+"_"+k] for k in ("baseline", "travel", "arm")], -1)
            np.testing.assert_array_equal(grid, np.tile(MOTIONS, (len(grid)//len(MOTIONS), 1)))
            pred = predictions[split]
            if split == "train":
                pred = pred[-1]
            rows[stem][split] = dict(
                turn=response(pred[:, 1:, :, :3], labels[split+"_rotation"][:, 1:], turn),
                travel=response(pred[:, 1:, :, 3], labels[split+"_translation"][:, 1:], travel))
    return rows


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, allow_nan=False))
