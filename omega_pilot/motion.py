"""Counterbalance two pools per path, keeping original scene roles and seeds."""

from .balance import View
from .regimes import STUDIES, configurations
from .scene import CameraPath

AXES = ((1, 0), (-1, 0), (0, 1), (0, -1))
PATHS = {pool: CameraPath(AXES[i // 2]) for i, pool in enumerate(STUDIES)}
CHANGED = tuple(pool for pool in STUDIES if PATHS[pool] != CameraPath())


def views(pool: int) -> list[View]:
    return [v for v in configurations(pool) if v.role != "score"]


def relation(pool: int, source: int) -> str:
    if source == pool:
        return "own"
    x, y = PATHS[pool].direction
    u, v = PATHS[source].direction
    return {1: "matched", -1: "opposite", 0: "orthogonal"}[x*u + y*v]
