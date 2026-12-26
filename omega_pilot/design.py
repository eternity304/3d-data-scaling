"""Balanced assignments and non-overlapping procedural scene seeds."""

import random
from dataclasses import dataclass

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


@dataclass(frozen=True)
class Plan:
    train: tuple[int, ...] = TRAIN
    score: tuple[int, ...] = SCORE
    dev: tuple[int, ...] = DEV
    orders: tuple[int, int] = ORDER_SEEDS
    mask_seed: int = MASK_SEED


PLANS = {
    "initial": Plan(),
    "replication": Plan(tuple(range(400, 416)), tuple(range(500, 504)),
                        tuple(range(600, 604)), (910, 911), 20261226),
}


def assignments(plan: Plan = PLANS["initial"]) -> list[tuple[int, ...]]:
    rng = random.Random(plan.mask_seed)
    masks = []
    for _ in range(8):
        mask = tuple(rng.randrange(2) for _ in plan.train)
        if mask in masks or complement(mask) in masks:
            raise ValueError("duplicated pair")
        masks.append(mask)
    return masks


def complement(mask: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(1 - bit for bit in mask)
