"""Fixed GPT-2-style removal bank design, adapted to the cached Ω projection."""

import numpy as np

from .regimes import EVALUATE, SCORE, STUDIES, TRAIN, configurations

N = TRAIN * len(STUDIES)
QUERIES = 50
BANK = 100
K = 3
EPOCHS = 4
BATCH = 32
SEEDS = (42, 43)
REPEAT_SEEDS = (44, 45, 46, 47)
REMOVAL_SEED = 20261225
METHODS = ("trajectory", "dot", "cosine", "norm", "wrong_query")


def split() -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    train = [(p, i) for p in STUDIES for i in range(TRAIN)]
    scenes = [(p, i) for i in range(EVALUATE // 2) for p in STUDIES]
    query = [(p, TRAIN + SCORE + 2*i + (j+i) % 2)
             for j, (p, i) in enumerate(scenes[:QUERIES])]
    views = {p: configurations(p) for p in STUDIES}
    training = {views[p][i].seed for p, i in train}
    testing = {views[p][i].seed for p, i in query}
    if training & testing or len(testing) != QUERIES:
        raise ValueError("overlapping scenes")
    return train, query


def order(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(N) for _ in range(EPOCHS)]).reshape(-1, BATCH)


def removals() -> np.ndarray:
    rng = np.random.default_rng(REMOVAL_SEED)
    rows = {}
    while len(rows) < BANK:
        rows[tuple(sorted(rng.choice(N, K, replace=False).tolist()))] = None
    return np.array(list(rows))


def proponents(scores: np.ndarray) -> np.ndarray:
    if scores.shape != (N, QUERIES) or not np.isfinite(scores).all():
        raise ValueError("invalid example by query score matrix")
    return np.argsort(-scores.T, axis=1, kind="stable")[:, :K]
