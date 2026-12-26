"""Validate the balanced CPU panel and summarize solver interventions."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .factor_panel import CONDITIONS, DESIGN, PATCH, SEEDS, SIZE
from .factor_prepare import FIELDS, GEOMETRY, METHODS


def load_bank(folder: Path, *, clips=False):
    record = json.loads((folder/"manifest.json").read_text())
    if (record["size"], record["patch"], tuple(record["fields"]), tuple(record["geometry"]),
            tuple(record["methods"])) != (SIZE, PATCH, FIELDS, GEOMETRY, METHODS):
        raise ValueError("wrong rendering or scoring schema")
    path = folder/"geometry.npz"
    if sha(path) != record["sha256"]:
        raise ValueError("geometry digest mismatch")
    with np.load(path) as z:
        bank = dict(z)
    np.testing.assert_array_equal(bank["design"], DESIGN)
    np.testing.assert_array_equal([x["condition"] for x in record["files"]], DESIGN)
    np.testing.assert_array_equal((bank["visible_z"] > 0).sum(1), bank["geometry"][:, 0])
    poses = bank["poses"].reshape(-1, 2, 4, 3, 4)
    np.testing.assert_array_equal(poses[:, 0], poses[:, 1])
    for i, row in enumerate(record["files"]):
        path = folder/f"clip-{i:03}.npy"
        if path.name != row["name"] or (clips and sha(path) != row["sha256"]):
            raise ValueError(f"changed input {i}")
    return bank


def assess(bank):
    n, k = len(SEEDS), len(CONDITIONS)
    g = bank["geometry"].reshape(n, k, 3, 3)
    e = bank["errors"].reshape(n, k, 3, len(METHODS), len(FIELDS))
    moving = np.asarray(CONDITIONS)[None, :, None, None, 0] > 0
    success = (e[..., 0] <= 2) & (~moving | (e[..., 1] <= 15))
    rows = []
    for j, condition in enumerate(CONDITIONS):
        vis, shift, parallax = np.moveaxis(g[:, j], -1, 0)
        rows.append(dict(condition=condition, visible_min=int(vis.min()),
                         visible_mean=float(vis.mean()), median_shift=float(np.median(shift)),
                         median_parallax=float(np.median(parallax)),
                         passed=success[:, j].sum((0, 1)).tolist()))
    summary = {}
    for i, name in enumerate(METHODS):
        r = e[..., i, 0]
        valid = np.isfinite(r)
        summary[name] = dict(passed=int(success[..., i].sum()), missing=int((~valid).sum()),
                             rotation=float(r[valid].mean()) if valid.any() else None)
    eligible = (np.isfinite(g).all() and g[..., 0].min() >= 32 and
                success[..., 0].mean((0, 2)).min() >= .99)
    return dict(eligible=bool(eligible), pairs=n*k*3, per_condition=n*3, methods=summary, rows=rows)


if __name__ == "__main__":
    print(json.dumps(assess(load_bank(Path(sys.argv[1]))), indent=2, allow_nan=False))
