"""Balanced assignments and non-overlapping procedural scene seeds."""

import random

TRAIN = tuple(range(100, 116))
SCORE = tuple(range(200, 204))
DEV = tuple(range(300, 304))
BASELINES = (0.10, 0.65)
MASK_SEED = 20261225
ORDER_SEEDS = (810, 811)


def validate_splits(*splits: tuple[int, ...]) -> None:
    seeds = [s for split in splits for s in split]
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate scene seed")


def assignments() -> list[tuple[int, ...]]:
    rng = random.Random(MASK_SEED)
    masks = []
    for _ in range(8):
        mask = tuple(rng.randrange(2) for _ in TRAIN)
        if mask in masks or complement(mask) in masks:
            raise ValueError("duplicated pair")
        masks.append(mask)
    return masks


def complement(mask: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(1 - bit for bit in mask)
