"""Finite motion on measured z-depth, with an explicit rotation-first convention."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Samples:
    pixels: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    pose: np.ndarray
    total: int


def sample(rgb, depth, k, pose, stride=16) -> Samples:
    """Unproject cell centers in the original image with OpenCV camera axes."""
    v, u = np.mgrid[stride//2:depth.shape[0]:stride, stride//2:depth.shape[1]:stride]
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    xy = np.stack([u[valid], v[valid]], axis=1)
    rays = np.column_stack((xy+.5, np.ones(len(xy)))) @ np.linalg.inv(k).T
    return Samples(xy, rays*z[valid, None], rgb[v[valid], u[valid]], pose, z.size)


def project(points):
    return points[:, :2]/points[:, 2:]


def alignment(a, b):
    """Cosine over whole flow fields. Pure rotations/translations have no sign."""
    scale = np.linalg.norm(a)*np.linalg.norm(b)
    if scale < 1e-12:
        return None
    return float(np.clip(np.sum(a*b)/scale, -1, 1))


def describe(anchor: Samples, rgb, depth, k, pose, tolerance=.02, min_matches=32) -> dict:
    rotation = pose[:, :3] @ anchor.pose[:, :3].T
    translation = pose[:, 3] - rotation @ anchor.pose[:, 3]
    rotated = anchor.points @ rotation.T
    target = rotated + translation
    i = np.flatnonzero((target[:, 2] > 1e-8) & (rotated[:, 2] > 1e-8))
    uv = project(target[i] @ k.T)
    h, w = depth.shape
    inside = (uv >= 0).all(1) & (uv < [w, h]).all(1)
    i = i[inside]
    u, v = np.floor(uv[inside]).astype(int).T
    ok = np.isclose(depth[v, u], target[i, 2], rtol=tolerance, atol=0.)
    i, u, v = i[ok], u[ok], v[ok]
    count = len(anchor.points)
    row = dict(valid=count, samples=anchor.total, matches=len(i),
               visibility=len(i)/count if count else None, usable=len(i) >= min_matches,
               rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1)/2, -1, 1)))),
               baseline=float(np.linalg.norm(translation)))
    if not row["usable"]:
        return row
    a, r, t = anchor.points[i], rotated[i], target[i]
    # Both terms use a common normalized plane, removing changes of intrinsics.
    spin, travel = project(r)-project(a), project(t)-project(r)
    normals = np.cross(r, t)/(np.linalg.norm(r, axis=1)*np.linalg.norm(t, axis=1))[:, None]
    angles = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(r, t), axis=1), (r*t).sum(1)))
    # The second singular value measures support for two independent epipolar
    # constraints on translation direction, conditional on known rotation.
    strength = np.linalg.svd(normals, compute_uv=False)[1]/np.sqrt(len(i))
    x, y = anchor.pixels[i].T
    color = anchor.colors[i].astype(float)
    row.update(rho=alignment(spin, travel), parallax_deg=float(np.median(angles)),
               displacement=float(np.median(np.linalg.norm(spin+travel, axis=1))),
               translation_strength=float(strength),
               rgb_mae=float(np.abs(color-rgb[v, u]).mean()),
               unwarped_mae=float(np.abs(color-rgb[y, x]).mean()))
    return row
