"""Measure camera geometry on the gallery preview without any model scores."""

import json

import numpy as np

from .gallery import PREVIEW, Condition, Gallery, render
from .scene import project


def visibility(item: Gallery) -> dict:
    """Reproject the anchor surface. Check both instance and support depth."""
    scene = item.views
    n = scene.depth.shape[-1]
    y, x = np.indices((n, n)) + .5 - n/2
    xyz = np.stack([x/scene.focal, y/scene.focal, np.ones_like(x)], axis=-1)
    xyz *= scene.depth[0, :, :, None]
    rays = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
    visible, outside, angles = [], [], []
    for i, pose in enumerate(scene.poses[1:], 1):
        center = -pose[:, :3].T @ pose[:, 3]
        coords = project(xyz, pose, scene.focal)
        u, v = np.floor(coords[..., :2] + n/2).astype(int).transpose(2, 0, 1)
        valid = (u>=0) & (v>=0) & (u<n) & (v<n) & (coords[..., 2]>0)
        pixels = (v[valid], u[valid])
        same = item.instances[i][pixels] == item.instances[0][valid]
        agree = np.isclose(scene.depth[i][pixels], coords[..., 2][valid], rtol=.005)
        outside.append(float(1-valid.mean()))
        visible.append(float((same & agree).sum()/valid.size))
        support = xyz[valid][same & agree] - center
        support /= np.linalg.norm(support, axis=-1, keepdims=True)
        cosine = (support*rays[valid][same & agree]).sum(-1)
        angles.append(float(np.median(np.rad2deg(np.arccos(cosine.clip(-1, 1))))))
    return dict(mean_visible=float(np.mean(visible)), mean_outside=float(np.mean(outside)),
                mean_median_parallax_deg=float(np.mean(angles)))


def preview(size: int = 96) -> dict:
    result = []
    for travel in (.10, .65):
        for turn in (.10, .65):
            for screen in (False, True):
                item = render(PREVIEW, Condition(travel, turn, screen, False), size)
                result.append(dict(travel=travel, turn=turn, screen=screen, **visibility(item)))
    return dict(seed=PREVIEW, size=size, results=result)


if __name__ == "__main__":
    print(json.dumps(preview(), indent=2, allow_nan=False))
