"""Immutable within-run and across-run intervention design. No model access."""

import hashlib
import json
from itertools import product

import numpy as np

STRATA = tuple(product((0, 1), (.16, .72), (-1, 1)))
REPLICATES, EPOCHS, BATCH = 16, 2, 16
N = len(STRATA)*REPLICATES
MASKS = 32
SCORE = tuple(range(87001, 87005))
EVAL = tuple(range(87101, 87109))
CHECK = tuple(range(861000, 861016))
QUERY = tuple(range(862000, 862016))
METHODS = ("tracin", "cosine", "geometry")


def order(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed+10000)
    return np.stack([rng.permutation(N) for _ in range(EPOCHS)]).reshape(-1, BATCH)


def masks(signs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Two balanced sweeps. One slot per stratum per mask, two visits per slot."""
    result = []
    for _ in range(2):
        # Complementary rows vary the number of reinforcing slots from 0 to 8.
        sign_rows = []
        for count in (0, 1, 2, 3, 4, 4, 4, 4):
            row = rng.permutation([1]*count + [-1]*(len(STRATA)-count))
            sign_rows.extend([row, -row])
        target = rng.permutation(sign_rows)
        slots = np.empty_like(target)
        for s in range(len(STRATA)):
            for sign in (-1, 1):
                choices = np.flatnonzero(signs[s] == sign)+s*REPLICATES
                slots[target[:, s] == sign, s] = rng.permutation(choices)
        result.append(slots)
    return np.vstack(result)


def design() -> dict:
    rng = np.random.default_rng(863000)
    signs = np.stack([rng.permutation([-1, 1]*8) for _ in STRATA])
    train = [dict(layout=860000+i, stratum=i//REPLICATES, arm=int(a))
             for i, a in enumerate(signs.ravel())]
    orders = {str(s): order(s).tolist() for s in SCORE+EVAL}
    return dict(version=1, train=train, strata=[list(x) for x in STRATA],
                check=list(CHECK), query=list(QUERY), masks=masks(signs, rng).tolist(),
                scoring=list(SCORE), evaluation=list(EVAL), orders=orders)


def fingerprint(plan: dict) -> str:
    data = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


if __name__ == "__main__":
    print(json.dumps(design(), separators=(",", ":")))
