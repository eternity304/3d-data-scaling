"""Paired motion alternatives and scene-matched sampling for a fixed token budget."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from .drone_data import sha
from .pretrain_data import PATCH, SCALE, SIDE
from .scene import CameraPath, render

TRAIN = range(790000, 792000)
EVAL = range(800000, 800032)
GRID = tuple(product((.16, .72), (.035, .145), (.85, 1.2), (-1, 1)))
POLICIES = ("random", "balanced")
SEEDS = (81001, 81002, 81003, 81004)


def sequences(seed: int, training: bool) -> list[dict]:
    """Each alternative keeps the travel, lens, support order and anchor fixed."""
    rng = np.random.default_rng(seed+120000)
    axis = (1, 0) if seed % 2 == 0 else (0, 1)
    if training:
        conditions = [(rng.uniform(.12, .8), rng.uniform(.02, .16),
                       rng.uniform(.82, 1.22), int(rng.choice([-1, 1])))]
    else:
        conditions = GRID
    clips = []
    for b, magnitude, lens, travel in conditions:
        order = np.r_[0, rng.permutation([1, 2, 3])]
        for arm in (-1, 1):
            turn = arm*travel*magnitude
            scene = render(seed, b*travel, SIDE, path=CameraPath(axis, turn=turn), focal_ratio=lens)
            poses = scene.poses[order]
            z = scene.depth[order, PATCH//2::PATCH, PATCH//2::PATCH]
            if z.min() <= 0:
                raise ValueError("missing patch depth")
            clips.append(dict(seed=seed, arm=arm, travel=travel, turn=turn, order=order, baseline=b,
                              rgb=np.rint(scene.rgb[order]*255).astype(np.uint8),
                              rotation=poses[:, :, :3].astype(np.float32),
                              translation=(poses[:, :, 3]/SCALE).astype(np.float32),
                              focal=np.float32(lens), depth=(z/SCALE).astype(np.float32)))
        np.testing.assert_array_equal(clips[-1]["rgb"][0], clips[-2]["rgb"][0])
    return clips


def schedules(seed: int, n: int, batch: int, steps: int) -> dict:
    """One pass over both candidates per scene per epoch. Couple policies by rank."""
    if n % batch or batch % 2 or steps*batch % (2*n):
        raise ValueError("need full paired epochs and even batches")
    rng = np.random.default_rng(seed+10000)
    result = {p: [] for p in POLICIES}
    for _ in range(steps*batch//(2*n)):
        scenes = rng.permutation(n).reshape(-1, batch)
        scores = rng.random(scenes.shape)
        second = rng.permutation(len(scenes))
        for policy, flags in zip(POLICIES, (scores < .5, scores.argsort(1).argsort(1) < batch//2),
                                 strict=True):
            first = 2*scenes+flags
            result[policy].extend((first, first[second] ^ 1))
    return {k: np.concatenate(v) for k, v in result.items()}


def prepare(dest: Path, workers=6):
    record = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split, seeds in (("train", TRAIN), ("evaluation", EVAL)):
            blocks = pool.map(sequences, seeds, [split == "train"]*len(seeds), chunksize=4)
            rows = [x for block in blocks for x in block]
            path = dest/f"{split}.npz"
            np.savez(path, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
            record[split] = dict(first=seeds.start, layouts=len(seeds), clips=len(rows), sha256=sha(path))
            print(split, record[split], flush=True)
            del rows
    (dest/"seal.json").write_text(json.dumps(record, indent=2)+"\n")
