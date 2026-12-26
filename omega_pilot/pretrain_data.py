"""Deterministic, disjoint four-view sequences for end-to-end pretraining."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .scene import CameraPath, render

SPLITS = {"train": (710000, 2000), "score": (720000, 128), "validate": (730000, 128)}
SIDE, PATCH = 64, 8
SCALE = 6.


def sequence(seed: int) -> dict:
    rng = np.random.default_rng(seed + 100000)
    direction = ((1, 0), (0, 1), (-1, 0), (0, -1))[rng.integers(4)]
    baseline = rng.uniform(.12, .8)
    path = CameraPath(direction, turn=rng.uniform(-.16, .16))
    views = render(seed, baseline, SIDE, path=path)
    order = np.r_[0, rng.permutation([1, 2, 3])]
    poses = views.poses[order]
    depth = views.depth[order, PATCH//2::PATCH, PATCH//2::PATCH]
    if depth.min() <= 0:
        raise ValueError("invalid patch-center depth")
    return dict(rgb=np.rint(255*views.rgb[order]).astype(np.uint8),
                depth=depth/SCALE, rotation=poses[:, :, :3].astype(np.float32),
                translation=(poses[:, :, 3]/SCALE).astype(np.float32),
                focal=np.float32(views.focal/SIDE), seed=seed, order=order,
                baseline=baseline, turn=path.turn, direction=direction)


def prepare(dest: Path) -> None:
    seal = {}
    for split, (start, size) in SPLITS.items():
        rows = [sequence(i) for i in range(start, start+size)]
        file = dest/f"{split}.npz"
        np.savez(file, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
        seal[split] = dict(start=start, count=size, sha256=sha(file))
        print(split, seal[split], flush=True)
    (dest/"seal.json").write_text(json.dumps(seal, indent=2)+"\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
