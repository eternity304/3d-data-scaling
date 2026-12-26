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


@dataclass(frozen=True)
class CameraPath:
    """Travel in the anchor image plane, optionally decoupling turn from travel."""

    direction: tuple[int, int] = (1, 0)
    focus: float | None = None
    turn: float | None = None  # explicit radians per unit path step

    def cameras(self, baseline: float, scene_focus: float) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = self.direction
        if dx**2 + dy**2 != 1 or self.direction not in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            raise ValueError("expected a signed coordinate axis")
        focus = scene_focus if self.focus is None else self.focus
        if not np.isfinite(focus) or focus <= 0:
            raise ValueError("expected positive finite focus")
        if self.turn is not None and (self.focus is not None or not np.isfinite(self.turn)):
            raise ValueError("use either focus or a finite explicit turn")
        basis = np.array([[dx, -dy, 0], [dy, dx, 0], [0, 0, 1]])
        steps = np.array([0.0, -1.0, 0.55, 1.25])
        offsets = steps * baseline
        angles = -np.arctan(offsets / focus) if self.turn is None else steps * self.turn
        centers = offsets[:, None] * basis[:, 0]
        rotations = np.stack([basis @ pose(0, a)[:, :3] @ basis.T for a in angles])
        translations = -rotations @ centers[..., None]
        return np.concatenate((rotations, translations), axis=-1), centers


def render(seed: int, baseline: float, size: int = 416, *,
           path: CameraPath = CameraPath(), texture_seed: int | None = None,
           focal_ratio: float | None = None) -> SceneViews:
    """Ray cast random textured rectangles in front of a textured background."""
    rng = np.random.default_rng(seed)
    focal = size * rng.uniform(0.82, 1.22)
    # Always consume the original draw so changing the lens preserves the world.
    if focal_ratio is not None:
        if not np.isfinite(focal_ratio) or focal_ratio <= 0:
            raise ValueError("expected positive focal length relative to image width")
        focal = size * focal_ratio
    focus = rng.uniform(3.6, 6.0)
    cameras, centers = path.cameras(baseline, focus)
    y, x = (np.indices((size, size), dtype=np.float32) + 0.5 - size / 2) / focal
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)
    # Draw far to near. Texture and geometry depend on the scene seed only.
    layers = [(8.0, 0.0, 0.0, 50.0, 50.0)]
    for z in sorted(rng.uniform(2.3, 6.8, 13), reverse=True):
        layers.append((z, *rng.uniform(-0.45, 0.45, 2) * z, *rng.uniform(0.3, 1.15, 2)))
    # A fresh surface realization preserves intrinsics, layout, and visibility.
    if texture_seed is not None:
        rng = np.random.default_rng(texture_seed)
    textures = rng.uniform(0.08, 0.95, (len(layers), 128, 128, 3)).astype(np.float32)
    frames, depths = [], []
    for camera, center in zip(cameras, centers, strict=True):
        directions = rays @ camera[:, :3].astype(np.float32)
        rgb = np.zeros_like(rays)
        depth = np.zeros_like(x)
        for (z, cx, cy, width, height), texture in zip(layers, textures, strict=True):
            distance = z / directions[..., 2]
            u = directions[..., 0] * distance + center[0] - cx
            v = directions[..., 1] * distance + center[1] - cy
            mask = (np.abs(u) < width) & (np.abs(v) < height)
            i = np.floor(u[mask] * 12).astype(int) % 128
            j = np.floor(v[mask] * 12).astype(int) % 128
            rgb[mask] = texture[j, i]
            depth[mask] = distance[mask]
        depth[: size // 16, : size // 16] = 0
        frames.append(rgb.transpose(2, 0, 1))
        depths.append(depth)
    return SceneViews(np.stack(frames), np.stack(depths), cameras, float(focal))
