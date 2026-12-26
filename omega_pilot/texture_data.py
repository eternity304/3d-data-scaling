"""A matched layout schedule and independent texture draws for the camera proxy."""

from itertools import product

import numpy as np

from .fit_data import MOTIONS, motion_grid
from .pretrain import STEPS

TRAIN = tuple(range(840000, 840004))
NOVEL = tuple(range(841000, 841016))
SEEDS = (85001, 85002, 85003, 85004)
POLICIES = ("fixed", "diverse")
AXES = ((1, 0), (0, 1))
BATCH = len(MOTIONS)*len(AXES)
TEXTURES = 10
BANKS = {
    "train": tuple((s, 842000+i*TEXTURES+t) for i, s in enumerate(TRAIN) for t in range(TEXTURES)),
    "fresh": tuple((s, 843000+i*4+t) for i, s in enumerate(TRAIN) for t in range(4)),
    "novel": tuple((s, 844000+i) for i, s in enumerate(NOVEL)),
}


def render_block(spec: tuple[int, int]) -> dict:
    layout, texture = spec
    rows = [r for axis in AXES for r in motion_grid(layout, axis, texture)]
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def verify(rows: dict, split: str) -> None:
    """Verify the exact order used by block indexing and counterfactual scoring."""
    grid = list(product(AXES, MOTIONS))
    for j, k in enumerate(("seed", "texture")):
        np.testing.assert_array_equal(rows[k], np.repeat([b[j] for b in BANKS[split]], BATCH))
    np.testing.assert_array_equal(rows["axis"], np.tile([axis for axis, _ in grid], (len(BANKS[split]), 1)))
    for j, k in enumerate(("baseline", "travel", "arm")):
        np.testing.assert_array_equal(rows[k], np.tile([m[j] for _, m in grid], len(BANKS[split])))
    for k in ("depth", "rotation", "translation", "focal"):
        blocks = rows[k].reshape(len(BANKS[split]), BATCH, -1)
        for i, (seed, _) in enumerate(BANKS[split]):
            if i and BANKS[split][i-1][0] == seed:
                np.testing.assert_array_equal(blocks[i], blocks[i-1])


def schedule(seed: int) -> dict[str, np.ndarray]:
    """Use all layouts each epoch and all texture IDs each ten epochs."""
    if STEPS % (len(TRAIN)*TEXTURES):
        raise ValueError("incomplete texture cycle")
    rng = np.random.default_rng(seed+10000)
    epochs = STEPS//len(TRAIN)
    layouts = np.stack([rng.permutation(len(TRAIN)) for _ in range(epochs)])
    draws = np.stack([rng.permutation(TEXTURES)
                      for _ in range(epochs//TEXTURES*len(TRAIN))])
    draws = draws.reshape(-1, len(TRAIN), TEXTURES).transpose(0, 2, 1).reshape(layouts.shape)
    fixed = draws[0, layouts]
    diverse = np.take_along_axis(draws, layouts, axis=1)
    return {k: (layouts*TEXTURES+t).ravel() for k, t in zip(POLICIES, (fixed, diverse), strict=True)}
