"""Camera paths with independently signed world travel and rotation."""

from itertools import product

import numpy as np

from .factor_panel import LENSES, MAGNITUDES, SIGNS
from .oracle_geometry import visible_pairs
from .scene import CameraPath, SceneViews, render

SEEDS = tuple(range(780000, 780016))
BASELINES = (.16, .72)
GROUPS = tuple(product(BASELINES, MAGNITUDES, LENSES, SIGNS))
ARMS = ("opposing", "reinforcing", "depth_control")
SIZES = (416, 512)
DESIGN = np.array([(s, *g, arm) for s in SEEDS for g in GROUPS for arm in range(len(ARMS))])


def views(seed, baseline, magnitude, lens, travel, turn, size, scale=1.):
    """Keep the world basis fixed. A negative baseline reverses only translation.

    Rendering at b / scale then scaling metric coordinates preserves the anchor
    exactly while changing scene depth, object sizes and texture pitch together.
    """
    if travel not in SIGNS or turn not in SIGNS or not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid signed path or world scale")
    axis = (0, 1) if seed % 2 else (1, 0)
    path = CameraPath(axis, turn=turn*magnitude)
    v = render(seed, travel*baseline/scale, size, path=path, focal_ratio=lens)
    poses = v.poses.copy()
    poses[:, :, 3] *= scale
    return SceneViews(v.rgb, v.depth*scale, poses, v.focal)


def geometry(v, patch):
    """Visibility fraction, shift in 416px units and parallax at each support."""
    side = v.depth.shape[-1]
    rows = []
    for j in range(1, 4):
        p = visible_pairs(v, j, patch)
        if not len(p.ids):
            rows.append([0., np.nan, np.nan])
            continue
        delta = np.linalg.norm(p.support-p.anchor, axis=1)
        other = p.xyz + v.poses[j, :, :3].T @ v.poses[j, :, 3]
        angle = np.arctan2(np.linalg.norm(np.cross(p.xyz, other), axis=1), (p.xyz*other).sum(1))
        rows.append([len(p.ids)/(side//patch)**2, np.median(delta)*416/side,
                     np.rad2deg(np.median(angle))])
    return np.array(rows)


def depth_scale(seed, group):
    """Search on low-resolution geometry only, before scoring any checkpoint."""
    b, mag, _, travel = group
    ref = geometry(views(seed, *group, travel, 80), 4)
    candidates = []
    for delta in np.linspace(3., 15., 13):
        scale = b/(b+delta*mag)
        g = geometry(views(seed, *group, -travel, 80, scale), 4)
        if g[:, 0].min() < .1:
            continue
        loss = np.mean(((g[:, :2]-ref[:, :2])/[.1, 10.])**2)
        candidates.append((loss, scale))
    if not candidates:
        raise ValueError("no visible control")
    return min(candidates)[1]


def comparable(g, pixels=10):
    """Same support index must satisfy both calipers at both native sizes."""
    diff = np.abs(g[..., 2, :, :, :2]-g[..., 1, :, :, :2])
    return (diff <= [pixels/100, pixels]).all(axis=(-1, -3))
