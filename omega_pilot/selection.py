"""Fixed-budget, paired training choices from the development query panel."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .regimes import STUDIES, TRAIN
from .specificity import METHODS
from .tda_design import BATCH, N, split

SEEDS = tuple(range(19100, 19116))
RANDOM_SEED = 19000
RANDOM_COUNT = 32
SCENES = N // 2


def balanced(values: np.ndarray) -> np.ndarray:
    """Maximize the sum at fixed scene and per-pool baseline counts."""
    if values.shape != (N,) or not np.isfinite(values).all():
        raise ValueError("expected one finite utility per training tuple")
    pairs = values.reshape(len(STUDIES), TRAIN//2, 2)
    priority = pairs[:, :, 1] - pairs[:, :, 0]
    ids = np.argsort(-priority, kind="stable", axis=1)[:, :TRAIN//4]
    wide = np.zeros(priority.shape, dtype=int)
    np.put_along_axis(wide, ids, 1, axis=1)
    return 2*np.arange(SCENES) + wide.ravel()


def policies(archive: Path, angles: np.ndarray) -> dict[str, np.ndarray]:
    hashes = json.loads((archive / "frozen.json").read_text())
    for f in ("means.npz", "design.json"):
        if hashlib.sha256((archive/f).read_bytes()).hexdigest() != hashes[f]:
            raise ValueError("unsealed development panel")
    plan = json.loads((archive / "design.json").read_text())
    if plan["train"] != [list(row) for row in split()[0]]:
        raise ValueError("changed training tuple order")
    with np.load(archive / "means.npz") as scores:
        result = {k: balanced(scores[k].mean(1)) for k in METHODS}
    result["geometry"] = balanced(angles)
    result["narrow"] = 2*np.arange(SCENES)
    result["wide"] = result["narrow"] + 1
    rng = np.random.default_rng(RANDOM_SEED)
    for i in range(RANDOM_COUNT):
        result[f"random_{i:02d}"] = balanced(rng.standard_normal(N))
    return result


def batches(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(SCENES) for _ in range(8)]).reshape(-1, BATCH)
