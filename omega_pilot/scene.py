"""Deterministic pinhole rendering. World axes match the anchor's OpenCV axes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SceneViews:
    rgb: np.ndarray  # NCHW, float32, [0, 1]
    depth: np.ndarray  # NHW, optical-axis metres, zero invalid
    poses: np.ndarray  # N x 3 x 4, camera from world
    focal: float  # square image, principal point at image centre


def pose(x: float, yaw: float) -> np.ndarray:
    """Camera centred on (x,0,0), yaw in radians about world y."""
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return np.column_stack((rotation, -rotation[:, 0] * x))


def project(xyz: np.ndarray, camera: np.ndarray, focal: float) -> np.ndarray:
    """Return centre-relative pixel coordinates and optical-axis depth."""
    p = xyz @ camera[:, :3].T + camera[:, 3]
    return np.concatenate((focal * p[..., :2] / p[..., 2:], p[..., 2:]), axis=-1)


def overlap(views: SceneViews) -> float:
    """Mean fraction of valid anchor points visible in the three support views."""
    z = views.depth[0]
    y, x = np.indices(z.shape) + 0.5 - z.shape[0] / 2
    xyz = np.stack((x * z / views.focal, y * z / views.focal, z), axis=-1)[z > 0]
    if not len(xyz):
        raise ValueError("empty anchor depth")
    n = z.shape[0]
    rates = []
    for camera, depth in zip(views.poses[1:], views.depth[1:], strict=True):
        pixels = project(xyz, camera, views.focal)
        u, v = np.floor(pixels[:, :2] + n / 2).astype(int).T
        inside = (0 <= u) & (u < n) & (0 <= v) & (v < n) & (pixels[:, 2] > 0)
        # Allow subpixel rounding on oblique surfaces.
        valid = np.isclose(depth[v[inside], u[inside]], pixels[inside, 2], rtol=0.005)
        rates.append(valid.sum() / len(xyz))
    return float(np.mean(rates))


def render(seed: int, baseline: float, size: int = 416) -> SceneViews:
    """Ray cast random textured rectangles in front of a textured background."""
    rng = np.random.default_rng(seed)
    focal = size * rng.uniform(0.82, 1.22)
    focus = rng.uniform(3.6, 6.0)
    offsets = np.array([0.0, -1.0, 0.55, 1.25]) * baseline
    cameras = np.stack([pose(x, -np.arctan(x / focus)) for x in offsets])
    y, x = (np.indices((size, size), dtype=np.float32) + 0.5 - size / 2) / focal
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)
    # Draw far to near. Texture and geometry depend on the scene seed only.
    layers = [(8.0, 0.0, 0.0, 50.0, 50.0)]
    for z in sorted(rng.uniform(2.3, 6.8, 13), reverse=True):
        layers.append((z, *rng.uniform(-0.45, 0.45, 2) * z, *rng.uniform(0.3, 1.15, 2)))
    textures = rng.uniform(0.08, 0.95, (len(layers), 128, 128, 3)).astype(np.float32)
    frames, depths = [], []
    for camera, offset in zip(cameras, offsets, strict=True):
        directions = rays @ camera[:, :3].astype(np.float32)
        rgb = np.zeros_like(rays)
        depth = np.zeros_like(x)
        for (z, cx, cy, width, height), texture in zip(layers, textures, strict=True):
            distance = z / directions[..., 2]
            u = directions[..., 0] * distance + offset - cx
            v = directions[..., 1] * distance - cy
            mask = (np.abs(u) < width) & (np.abs(v) < height)
            i = np.floor(u[mask] * 12).astype(int) % 128
            j = np.floor(v[mask] * 12).astype(int) % 128
            rgb[mask] = texture[j, i]
            depth[mask] = distance[mask]
        depth[: size // 16, : size // 16] = 0
        frames.append(rgb.transpose(2, 0, 1))
        depths.append(depth)
    return SceneViews(np.stack(frames), np.stack(depths), cameras, float(focal))
