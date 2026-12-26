"""Design for the mixed-motion holdout. No model imports or observed outcomes."""

from random import Random

from .balance import balanced_masks, pairs
from .design import complement
from .motion import CHANGED

N_PAIRS = 48
MASK_SEED = 91200
DRAW_SEED = 91300
DRAWS = 64
BUDGETS = (1, 2, 4, 8, 16)
GRID = (1, 2, 3, 5, 6, 7)  # eighths


def assignments(pool: int) -> list[list[int]]:
    """Adjacent arms form a pair. Exclude previous masks in both orientations."""
    if pool not in CHANGED:
        raise ValueError("require a redirected pool")
    used = {bits for m in pairs(pool) for bits in (m, complement(m))}
    available = [m for m in balanced_masks() if m not in used]
    rng = Random(MASK_SEED + pool)
    result = []
    for mask in rng.sample(available, N_PAIRS):
        if rng.randrange(2):
            mask = complement(mask)
        for bits in (mask, complement(mask)):
            result.append([2*i + bit for i, bit in enumerate(bits)])
    return result


def permutations(pool: int) -> list[list[int]]:
    rng = Random(DRAW_SEED + pool)
    return [rng.sample(range(16), 16) for _ in range(DRAWS)]
