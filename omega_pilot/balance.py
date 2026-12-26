"""Sampling at fixed camera baseline counts. Uses no model outputs."""

from dataclasses import dataclass
from itertools import combinations, product
from random import Random

from .design import BASELINES, complement

POOLS = tuple(range(4))
PAIRS = 24
ORDERS = ((0, 1, 2, 3), (3, 2, 1, 0))


@dataclass(frozen=True)
class View:
    role: str
    seed: int
    baseline: float


def views(pool: int) -> list[View]:
    start = 1000 + pool * 100
    train = [View("train", start + i, b) for i in range(16) for b in BASELINES]
    queries = [View(role, start + offset + i, BASELINES[i % 2])
               for role, offset in (("score", 20), ("dev", 30)) for i in range(4)]
    return train + queries


def balanced_masks() -> list[tuple[int, ...]]:
    """Enumerate one orientation of each balanced complementary pair."""
    patterns = [tuple(int(j in selected) for j in range(4))
                for selected in combinations(range(4), 2)]
    return [sum(blocks, ()) for blocks in product(patterns, repeat=4) if not blocks[0][0]]


def pairs(pool: int) -> list[tuple[int, ...]]:
    """Sample without replacement from 648 unordered complementary pairs."""
    choices = balanced_masks()
    rng = Random(7300 + pool)
    return [m if rng.randrange(2) else complement(m) for m in rng.sample(choices, PAIRS)]


def arm_indices(pool: int) -> list[list[int]]:
    """Adjacent rows form a pair. Each row indexes the 32 training tensors."""
    return [[2*i + wide for i, wide in enumerate(bits)]
            for mask in pairs(pool) for bits in (mask, complement(mask))]
