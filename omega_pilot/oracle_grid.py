"""Post hoc check for anchor phase and even-cell center conventions."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .drone_data import sha
from .oracle_geometry import essential, pnp, quantize, visible_pairs, wahba
from .oracle_run import PATCH, SIDE, score, views

REF = Path(__file__).resolve().parents[1]/"research/oracle-28524"


def aligned(pairs, cell):
    """Round displacement relative to the true anchor. Zero motion stays zero."""
    return pairs.anchor + cell*np.rint((pairs.support-pairs.anchor)/cell)


def centered(pairs):
    """Both endpoints at geometric cell centers with the sampled anchor depth."""
    uv = pairs.anchor-.5
    xyz = pairs.xyz.copy()
    xyz[:, :2] = uv*xyz[:, 2:]/pairs.focal
    return replace(pairs, xyz=xyz, anchor=uv), quantize(pairs.support, PATCH, SIDE)-.5


def check(dest):
    import cv2

    cv2.setNumThreads(1)
    record = json.loads((REF/"design.json").read_text())
    if sha(REF/"oracle.npz") != record["sha256"]:
        raise ValueError("changed oracle archive")
    with np.load(REF/"oracle.npz") as data:
        design = data["design"]
    cases = (1, 2, 4, 8, "center")
    rows = []
    for index, row in enumerate(design):
        seed, b, turn, j, n = row[:5]
        j = int(j)
        if j == 1:
            clip = views(int(seed), b, turn)
        pairs = visible_pairs(clip, j, PATCH)
        if n != len(pairs.ids):
            raise ValueError("changed visible queries")
        values = []
        for case in cases:
            size = PATCH if case == "center" else case
            query, target = centered(pairs) if case == "center" else (pairs, aligned(pairs, size))
            cv2.setRNGSeed(int(seed)*100 + index % 60 + 1)
            rays = essential(query, target, size) if b else wahba(query, target)
            values.append(score(pnp(query, target), clip.poses[j], query, target))
            values.append(score(rays, clip.poses[j], query, target, bool(b)))
        rows.append(values)
    target = dest/"grid.npz"
    np.savez_compressed(target, design=design, metrics=rows)
    config = dict(oracle_sha=record["sha256"], sha256=sha(target), cv2=cv2.__version__,
                  methods=[f"{method}_{case}" for case in cases for method in ("pnp", "rays")])
    (dest/"grid.json").write_text(json.dumps(config, indent=2)+"\n")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
