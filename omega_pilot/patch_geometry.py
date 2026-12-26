"""Visible anchor patch labels and a simulator-specific RGB lookup control."""

import numpy as np

from .pretrain_data import PATCH, SIDE
from .scene import SceneViews, project
from .stage1_pixels import unique_pixels

WIDTH = SIDE // PATCH
COUNT = WIDTH**2
XY = np.array([(i % WIDTH, i // WIDTH) for i in range(COUNT)])


def labels(views: SceneViews, order: np.ndarray) -> np.ndarray:
    """Label the central sample and count pixels mapping to that same support cell."""
    y, x = np.indices((SIDE, SIDE))
    z = views.depth[0]
    pixels = np.stack((x+.5, y+.5), -1)
    xyz = np.dstack(((pixels-SIDE/2)*z[..., None]/views.focal, z))
    xyz[z <= 0] = (0, 0, 8)  # Invalid anchor pixels never enter visibility.
    center = (slice(PATCH//2, None, PATCH),)*2
    rows = []
    for i in order[1:]:
        projected = project(xyz, views.poses[i], views.focal)
        screen = projected[..., :2]+SIDE/2
        u, v = np.floor(screen).astype(int).transpose(2, 0, 1)
        valid = (z > 0) & (projected[..., 2] > 0) & (u >= 0) & (u < SIDE) & (v >= 0) & (v < SIDE)
        visible = np.zeros_like(valid)
        visible[valid] = np.isclose(views.depth[i, v[valid], u[valid]],
                                    projected[..., 2][valid], rtol=.005)
        cell = np.where(visible, v//PATCH*WIDTH + u//PATCH, -1)
        target = cell[center]
        matches = cell.reshape(WIDTH, PATCH, WIDTH, PATCH) == target[:, None, :, None]
        support = np.where(target >= 0, matches.sum((1, 3)), 0)
        distance = np.linalg.norm(screen[center]-pixels[center], axis=-1)
        rows.append(np.stack([target, support, distance], -1).reshape(COUNT, 3))
    return np.stack(rows)


def patch_votes(clip: np.ndarray) -> np.ndarray:
    """One vote per unique shared color. Repeated colors in either view abstain."""
    def keys(image):
        colors, xy = unique_pixels(image)
        x, y = ((xy+SIDE/2)//PATCH).astype(int).T
        return colors, y*WIDTH+x

    anchor, a = keys(clip[0])
    votes = np.zeros((len(clip)-1, COUNT, COUNT), dtype=np.int32)
    for i, image in enumerate(clip[1:]):
        other, b = keys(image)
        _, src, dest = np.intersect1d(anchor, other, assume_unique=True, return_indices=True)
        np.add.at(votes[i], (a[src], b[dest]), 1)
    return votes


def shuffle_surfaces(rgb: np.ndarray) -> np.ndarray:
    """Swap support texture draws in each pair before the forward pass."""
    if len(rgb) % 2:
        raise ValueError("unpaired textures")
    result = rgb.copy()
    result[:, 1:] = rgb[np.arange(len(rgb)) ^ 1, 1:]
    return result
