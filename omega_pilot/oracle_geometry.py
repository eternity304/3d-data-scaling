"""Calibrated pose recovery. Pixel coordinates use the optical center as origin."""

from dataclasses import dataclass

import numpy as np

from .scene import SceneViews, project


@dataclass(frozen=True)
class Pairs:
    ids: np.ndarray
    xyz: np.ndarray
    anchor: np.ndarray
    support: np.ndarray
    focal: float


@dataclass(frozen=True)
class Solution:
    rotation: np.ndarray
    translation: np.ndarray
    valid: int


def visible_pairs(views: SceneViews, index: int, patch: int) -> Pairs:
    """Use the pilot's central pixel per anchor patch, with visibility fixed before rounding."""
    side = views.depth.shape[-1]
    if side % patch or index < 1:
        raise ValueError("need a tiled grid and a support view")
    centers = np.arange(patch//2, side, patch)
    x, y = np.meshgrid(centers, centers)
    uv = np.stack([x, y], -1).reshape(-1, 2)+.5-side/2
    z = views.depth[0, y, x].ravel()
    xyz = np.column_stack((uv/views.focal, np.ones(len(z))))*z[:, None]
    ids = np.flatnonzero(z > 0)
    p = project(xyz[ids], views.poses[index], views.focal)
    u, v = np.floor(p[:, :2]+side/2).astype(int).T
    inside = (p[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < side) & (v < side)
    valid = np.zeros(len(p), dtype=bool)
    depth = views.depth[index, v[inside], u[inside]]
    valid[inside] = np.isclose(depth, p[inside, 2], rtol=.005)
    ids = ids[valid]
    return Pairs(ids, xyz[ids], uv[ids], np.ascontiguousarray(p[valid, :2]), views.focal)


def quantize(xy: np.ndarray, cell: int, side: int) -> np.ndarray:
    """Represent each destination cell by the center of its central sampled pixel."""
    if cell < 1 or side % cell:
        raise ValueError("invalid grid")
    return np.floor((xy+side/2)/cell)*cell + cell//2+.5-side/2


def degrees(rotation: np.ndarray) -> float:
    sine = np.linalg.norm(rotation-rotation.T)/np.sqrt(8)
    cosine = (np.trace(rotation)-1)/2
    return float(np.rad2deg(np.arctan2(sine, cosine)))


def direction_error(t: np.ndarray, target: np.ndarray) -> float:
    if np.linalg.norm(target) < 1e-10 or np.linalg.norm(t) < 1e-10:
        return np.nan
    return float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(t, target)), t @ target)))


def rays(xy, focal):
    x = np.column_stack([xy/focal, np.ones(len(xy))])
    return x/np.linalg.norm(x, axis=1, keepdims=True)


def wahba(pairs: Pairs, support: np.ndarray) -> Solution | None:
    if len(support) < 3:
        return None
    a = rays(pairs.anchor, pairs.focal)
    b = rays(support, pairs.focal)
    u, s, vt = np.linalg.svd(b.T @ a)
    if s[1] <= s[0]*1e-8:
        return None
    u[:, -1] *= np.linalg.det(u @ vt)
    return Solution(u @ vt, np.zeros(3), len(support))


def pnp(pairs: Pairs, support: np.ndarray) -> Solution | None:
    """Privileged anchor depth. Use identical untrimmed fits for the oracle grids."""
    import cv2

    if len(support) < 6:
        return None
    k = np.diag([pairs.focal, pairs.focal, 1.])
    try:
        ok, r, t = cv2.solvePnP(pairs.xyz, support, k, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return None
        r, t = cv2.solvePnPRefineLM(pairs.xyz, support, k, None, r, t)
        rotation = cv2.Rodrigues(r)[0]
    except cv2.error:
        return None
    positive = np.count_nonzero(pairs.xyz @ rotation[2] + t[2, 0] > 0)
    if positive < .9*len(support) or not np.isfinite(t).all():
        return None
    return Solution(rotation, t.ravel(), int(positive))


def essential(pairs: Pairs, support: np.ndarray, cell: int) -> Solution | None:
    """No depth supplied. Recover the signed translation using cheirality."""
    import cv2

    if len(support) < 8 or np.allclose(pairs.anchor, support):
        return None
    k = np.diag([pairs.focal, pairs.focal, 1.])
    try:
        e, mask = cv2.findEssentialMat(pairs.anchor, support, k, method=cv2.RANSAC, prob=.999,
                                       threshold=max(1e-4, cell*.55), maxIters=96)
        if e is None or e.shape != (3, 3):
            return None
        # A 50-baseline cutoff would reject most of the low-parallax arm.
        n, r, t, _, _ = cv2.recoverPose(e, pairs.anchor, support, k,
                                          distanceThresh=1e6, mask=mask)
    except cv2.error:
        return None
    if n < max(6, len(support)/2) or not np.isfinite(r).all() or not np.isfinite(t).all():
        return None
    return Solution(r, t.ravel(), int(n))


def reconstruction(pairs: Pairs, support: np.ndarray, sol: Solution, baseline: float):
    """Scale-free angular pose is already fixed. Use baseline length for scoring depth only."""
    import cv2

    p0 = np.eye(3, 4)
    p1 = np.column_stack([sol.rotation, baseline*sol.translation/np.linalg.norm(sol.translation)])
    h = cv2.triangulatePoints(p0, p1, pairs.anchor.T/pairs.focal, support.T/pairs.focal)
    valid = np.abs(h[3]) > 1e-12
    xyz = np.zeros_like(pairs.xyz)
    xyz[valid] = (h[:3, valid]/h[3, valid]).T
    valid &= (xyz[:, 2] > 0) & ((xyz @ p1[2, :3]+p1[2, 3]) > 0)
    relative = np.abs(xyz[:, 2]/pairs.xyz[:, 2]-1)
    return float(np.mean(valid & (relative < .10))), float(np.mean(valid))


def robust_pnp(pairs: Pairs, support: np.ndarray, tolerance: float) -> Solution | None:
    """Fixed RANSAC budget for comparisons involving predicted target patches."""
    import cv2

    if len(support) < 8:
        return None
    k = np.diag([pairs.focal, pairs.focal, 1.])
    try:
        ok, r, t, mask = cv2.solvePnPRansac(
            pairs.xyz, support, k, None, iterationsCount=96, reprojectionError=tolerance,
            confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or mask is None or len(mask) < 6:
            return None
        idx = mask.ravel()
        r, t = cv2.solvePnPRefineLM(pairs.xyz[idx], support[idx], k, None, r, t)
        rotation = cv2.Rodrigues(r)[0]
    except cv2.error:
        return None
    positive = np.count_nonzero(pairs.xyz @ rotation[2]+t[2, 0] > 0)
    if positive < .9*len(support) or not np.isfinite(t).all():
        return None
    return Solution(rotation, t.ravel(), len(mask))
