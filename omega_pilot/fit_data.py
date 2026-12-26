"""Matched four-view motion banks for a fixed-batch memorization check."""

from itertools import product

import numpy as np

from .pretrain_data import PATCH, SCALE, SIDE
from .scene import CameraPath, render

TRAIN = (820000, 820001)
NOVEL = tuple(range(821000, 821016))
MOTIONS = tuple(product((.16, .72), (-1, 1), (-1, 1)))
SEEDS = (83001, 83002)
WIDTHS = (64, 128)
OBJECTIVES = ("joint", "camera")


def clips(seed: int, retexture: bool = False):
    axis = (1, 0) if seed % 2 == 0 else (0, 1)
    texture = seed + 2000 if retexture else None
    yield from motion_grid(seed, axis, texture)


def motion_grid(seed: int, axis: tuple[int, int], texture: int | None):
    """Keep world and pose labels fixed while varying surface appearance."""
    for baseline, travel, arm in MOTIONS:
        turn = .145*travel*arm
        scene = render(seed, baseline*travel, SIDE, path=CameraPath(axis, turn=turn),
                       focal_ratio=1., texture_seed=texture)
        depth = scene.depth[:, PATCH//2::PATCH, PATCH//2::PATCH]
        if depth.min() <= 0:
            raise ValueError("invalid patch depth")
        yield dict(seed=seed, texture=texture if texture is not None else -1, baseline=baseline,
                   travel=travel, arm=arm, turn=turn, axis=axis,
                   rgb=np.rint(scene.rgb*255).astype(np.uint8),
                   rotation=scene.poses[:, :, :3].astype(np.float32),
                   translation=(scene.poses[:, :, 3]/SCALE).astype(np.float32),
                   depth=depth/SCALE, focal=np.float32(scene.focal/SIDE))


def bank(seeds: tuple[int, ...], retexture: bool = False) -> dict[str, np.ndarray]:
    rows = [row for seed in seeds for row in clips(seed, retexture)]
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}
