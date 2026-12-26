"""Collect the six changed pools and one real evaluation sequence in one allocation."""

import os
import sys
from functools import partial
from pathlib import Path

from .eth3d import load_windows
from .motion import CHANGED, PATHS, views
from .regime_extract import extract, prepare
from .run import SIZE


def prepare_motion(view, *, pool: int):
    scene, meta = prepare(view, path=PATHS[pool])
    return scene, dict(meta, direction=PATHS[pool].direction)


def groups(archive: Path):
    windows = load_windows(archive, SIZE)
    synthetic = [(pool, views(pool), partial(prepare_motion, pool=pool)) for pool in CHANGED]
    return [*synthetic, ("real", windows, lambda window: window)]


if __name__ == "__main__":
    archive = Path(os.environ["GEOMETRY_ROOT"]) / "datasets/eth3d/cables_2_mono.zip"
    extract(Path(sys.argv[1]), groups(archive))
