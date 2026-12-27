"""Masked patch targets for the proposed higher-resolution geometry proxy."""

from dataclasses import dataclass

import numpy as np

from .patch_geometry import labels
from .pretrain_data import PATCH, SCALE
from .scene import SceneViews


@dataclass(frozen=True)
class PatchTargets:
    depth: np.ndarray         # [view, row, col], training units, zero invalid
    valid: np.ndarray         # mask depth and point losses before reducing
    match: np.ndarray         # [support, anchor patch], -1 invalid
    same_cell: np.ndarray     # count of anchor pixels supporting the central match


def targets(views: SceneViews, order: np.ndarray, patch: int = PATCH) -> PatchTargets:
    """Project anchor patch centers into the requested support order."""
    n = len(views.depth)
    if (order.shape != (n,) or n < 2 or not np.issubdtype(order.dtype, np.integer)
            or order[0] != 0 or not np.array_equal(np.sort(order), np.arange(n))):
        raise ValueError("expected an anchor-first view permutation")
    if (not np.isfinite(views.depth).all() or (views.depth < 0).any()
            or not np.isfinite(views.focal) or views.focal <= 0):
        raise ValueError("invalid camera or depth")
    raw = labels(views, order, patch)
    depth = views.depth[order, patch//2::patch, patch//2::patch]/SCALE
    valid = depth > 0
    if not valid.any(axis=(1, 2)).all():
        raise ValueError("frame without valid depth targets")
    match = raw[..., 0].astype(np.int64)
    count = raw[..., 1].astype(np.int32)
    if np.any((match >= 0) != (count > 0)) or np.any(match[:, ~valid[0].ravel()] >= 0):
        raise ValueError("inconsistent projection mask")
    return PatchTargets(depth, valid, match, count)
