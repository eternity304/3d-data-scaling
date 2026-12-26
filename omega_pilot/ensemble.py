"""Independent scoring and evaluation design for the order-averaging study."""

import json
from pathlib import Path

import numpy as np

from .tda_design import (BANK, K, N, QUERIES, REPEAT_SEEDS, SEEDS, order,
                         proponents, removals, split)

SCORING = tuple(range(6100, 6116))
EVALUATION = tuple(range(7200, 7216))
BANK_SEED = 8300
METHODS = ("trajectory", "cosine")
SIZES = (1, 2, 4, 8, 16)


def fresh_bank(previous_top: dict) -> np.ndarray:
    banned = set(map(tuple, removals()))
    for top in previous_top.values():
        banned.update(tuple(sorted(ids)) for ids in top)
    rng = np.random.default_rng(BANK_SEED)
    chosen = []
    while len(chosen) < BANK:
        ids = tuple(sorted(rng.choice(N, K, replace=False).tolist()))
        if ids not in banned:
            chosen.append(ids)
            banned.add(ids)
    return np.array(chosen)


def design(previous: Path) -> dict:
    prior = json.loads((previous / "original/top.json").read_text())
    schedule_ids = (*SCORING, *EVALUATION, *SEEDS, *REPEAT_SEEDS)
    schedules = {s: order(s) for s in schedule_ids}
    if len({arr.tobytes() for arr in schedules.values()}) != len(schedule_ids):
        raise ValueError("overlapping schedules")
    train, query = split()
    return dict(train=train, query=query, bank_seed=BANK_SEED, removed=fresh_bank(prior).tolist(),
                scoring=SCORING, evaluation=EVALUATION,
                orders={s: schedules[s].tolist() for s in (*SCORING, *EVALUATION)})


def policies(members: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    result = {}
    for method in METHODS:
        scores = members[method]
        if scores.shape != (len(SCORING), N, QUERIES) or not np.isfinite(scores).all():
            raise ValueError("expected one finite score matrix per order")
        result[method] = scores.mean(0)
        result[method + "_wrong"] = np.roll(result[method], -1, axis=1)
        for suffix, half in zip(("a", "b"), np.split(scores, 2), strict=True):
            result[method + "_" + suffix] = half.mean(0)
    return result


def selections(members: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: proponents(v) for k, v in policies(members).items()}
