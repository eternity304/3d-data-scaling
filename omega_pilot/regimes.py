"""Prospective camera-regime study. All splits contain paired observations."""

from .balance import View
from .design import BASELINES

STUDIES = tuple(range(10, 18))
REGIMES = ("narrow", "wide")
POLICIES = (*REGIMES, "mixed", "train", "match")
TRAIN = 32
SCORE = 16
EVALUATE = 16


def configurations(pool: int) -> list[View]:
    if pool not in STUDIES:
        raise ValueError("unknown prospective pool")
    return [View(role, 10000 + 100 * pool + i, baseline)
            for role, scenes in (("train", range(16)), ("score", range(16, 24)),
                                 ("evaluate", range(24, 32)))
            for i in scenes for baseline in BASELINES]


def query_indices(pool: int) -> dict[str, list[int]]:
    """All three external scores use one observation per scoring scene."""
    first = list(range(TRAIN, TRAIN + SCORE, 2))
    return {"narrow": first, "wide": [i+1 for i in first],
            "mixed": [i + (j+pool) % 2 for j, i in enumerate(first)],
            "train": list(range(TRAIN))}
