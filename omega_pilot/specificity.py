"""Test attribution by exchanging the recipient of an identical deletion."""

from pathlib import Path

import numpy as np

from .balance import POOLS, views
from .benchmark_analysis import BASE, collect, load
from .design import BASELINES
from .regimes import configurations
from .tda_design import K, N, order, split

SCORING = tuple(range(16100, 16116))
EVALUATION = tuple(range(17200, 17216))
METHODS = ("activation", "dot", "cosine", "tracin", "trak", "trajectory",
           "source", "ekfac", "astra", "ggn", "hvp")
DRAWS = 10000


def design() -> dict:
    train, previous = split()
    seen = {configurations(p)[i].seed for p, i in train + previous}
    queries = [(p, i) for p in POOLS for i in range(16)]
    scenes = [views(p)[i] for p, i in queries]
    if seen.intersection(v.seed for v in scenes) or len({v.seed for v in scenes}) != 32:
        raise ValueError("expected 32 new scenes for attribution")
    for a, b in zip(scenes[::2], scenes[1::2], strict=True):
        if a.seed != b.seed or (a.baseline, b.baseline) != BASELINES:
            raise ValueError("unpaired queries")
    batches = {s: order(s) for s in (*SCORING, *EVALUATION)}
    if len({x.tobytes() for x in batches.values()}) != len(SCORING) + len(EVALUATION):
        raise ValueError("overlapping schedules")
    return dict(train=train, queries=queries, scoring=SCORING, evaluation=EVALUATION,
                orders={s: x.tolist() for s, x in batches.items()})


def selections(means: dict) -> tuple[dict, np.ndarray]:
    """Retain ties by training tuple index and compress identical removals."""
    top = {}
    for m in METHODS:
        values = means[m]
        if values.shape != (N, 64) or not np.isfinite(values).all():
            raise ValueError("expected finite training by paired-query scores")
        top[m] = np.sort(np.argsort(-values.T, axis=1, kind="stable")[:, :K], axis=1)
    return top, np.unique(np.concatenate(list(top.values())), axis=0)


def contrasts(cross: np.ndarray) -> dict[str, np.ndarray]:
    """Order × donor query × recipient query. Adjacent queries share a scene."""
    if (cross.ndim != 3 or cross.shape[1] != cross.shape[2] or cross.shape[1] % 2
            or cross.shape[1] < 4 or not np.isfinite(cross).all()):
        raise ValueError("expected paired square finite outcomes")
    i = np.arange(cross.shape[1])
    own = cross[:, i, i]
    paired = cross[:, i, i ^ 1]
    others = cross.reshape(len(cross), len(i), -1, 2).mean(axis=2)
    count = len(i) // 2
    same = (others[:, i, i % 2]*count - own) / (count - 1)
    return dict(own=own, other_scene=same, other_baseline=paired,
                scene_gain=own-same, baseline_gain=own-paired)


def coverage(ids: np.ndarray, scenes: np.ndarray, wide: np.ndarray) -> dict:
    """A useful match must be a distinct set, including when scores tie."""
    bags = np.sort(scenes[ids], axis=1)
    counts = wide[ids].sum(1)
    rows = np.sort(ids, axis=1)
    different = (rows[:, None] != rows).any(2)
    matched = different & (counts[:, None] == counts)
    exact = matched & (bags[:, None] == bags).all(2)
    return dict(total=len(ids), same_count=int(matched.any(1).sum()),
                same_count_and_scenes=int(exact.any(1).sum()))


def audit(root: Path) -> dict:
    """Offline feasibility and random-assignment scale on the old panel."""
    _, bank, _, means, _ = collect(root)
    plan = load(root / BASE / "design.json")
    v = [configurations(p)[i] for p, i in plan["train"]]
    scenes = np.array([row.seed for row in v])
    wide = np.array([row.baseline == max(BASELINES) for row in v])
    sets = {m: np.argsort(-means[m].T, axis=1, kind="stable")[:, :K] for m in METHODS}
    sets["bank"] = np.array(plan["removed"])
    matches = {m: coverage(ids, scenes, wide) for m, ids in sets.items()}
    q = np.array([configurations(p)[i].baseline for p, i in plan["query"]])
    rng = np.random.default_rng(18101)
    noise = {}
    for level in BASELINES:
        measured = bank.mean(0)[:, q == level]
        n = measured.shape[1]
        centered = (measured - measured.mean(1, keepdims=True)) * n / (n - 1)
        ids = rng.integers(len(measured), size=(DRAWS, n))
        gaps = centered[ids, np.arange(n)].mean(1)
        noise[str(level)] = dict(n=n, sd=float(gaps.std(ddof=1)),
                                 interval=np.quantile(gaps, [.025, .975]).tolist())
    return dict(coverage=matches, random_assignment=noise)
