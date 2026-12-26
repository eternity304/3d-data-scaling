"""Counterfactual paths with a common anchor and independent surface appearance."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from .pretrain_data import PATCH, SCALE, SIDE
from .pretrain_model import Geometry
from .scene import CameraPath, SceneViews, overlap, render

SEEDS = tuple(range(750000, 750032))
BASELINES = (.16, .72)
TURNS = (.035, .145)
SIGNS = (-1, 1)
# Explicit array layout for every measurement and matched intervention.
FACTORS = ("scene", "baseline", "turn", "travel_sign", "turn_sign", "texture")
LEVELS = (BASELINES, TURNS, SIGNS, SIGNS, (0, 1))
GRID = tuple(len(level) for level in LEVELS)
STEPS = np.array([-1., .55, 1.25])


@dataclass(frozen=True)
class Panel:
    rgb: torch.Tensor
    truth: Geometry
    visibility: np.ndarray
    axis: np.ndarray
    steps: np.ndarray
    manifest: list

    def batch(self, sl: slice) -> tuple[torch.Tensor, Geometry]:
        y = self.truth
        return self.rgb[sl].float()/255, Geometry(y.rotation[sl], y.translation[sl],
                                                  y.depth[sl], y.focal[sl])


def panel(seeds=SEEDS, *,
          on_geometry: Callable[[SceneViews, np.ndarray], None] | None = None) -> Panel:
    """Optionally inspect full geometry once per path before discarding dense depths."""
    images, poses, depths, focals, visibility, axis, steps, manifest = ([] for _ in range(8))
    for seed in seeds:
        dim = seed % 2
        permutation = np.random.default_rng(seed+200000).permutation(3)
        order = np.r_[0, permutation+1]
        manifest.append(dict(seed=seed, axis=dim, order=order.tolist(), second_texture=seed+100000))
        anchors = {}
        for baseline, turn, travel_sign, turn_sign, texture in product(*LEVELS):
            direction = (travel_sign, 0) if dim == 0 else (0, travel_sign)
            # Reversing the direction also flips the local turn basis.
            path = CameraPath(direction, turn=turn*travel_sign*turn_sign)
            views = render(seed, baseline, SIDE, path=path,
                           texture_seed=seed+100000 if texture else None)
            rgb = np.rint(views.rgb[order]*255).astype(np.uint8)
            if not np.array_equal(anchors.setdefault(texture, rgb[0]), rgb[0]):
                raise ValueError("motion changed the anchor")
            sample = views.depth[order, PATCH//2::PATCH, PATCH//2::PATCH]
            if texture:
                if not (np.array_equal(depths[-1], sample) and
                        np.array_equal(poses[-1], views.poses[order]) and
                        focals[-1] == views.focal and not np.array_equal(images[-1], rgb)):
                    raise ValueError("invalid texture intervention")
                visibility.append(visibility[-1])
            else:
                if on_geometry is not None:
                    on_geometry(views, order)
                visibility.append(overlap(views))
            images.append(rgb)
            depths.append(sample)
            poses.append(views.poses[order])
            focals.append(views.focal)
            axis.append(dim)
            steps.append(STEPS[permutation])
    camera = torch.from_numpy(np.stack(poses)).float()
    truth = Geometry(camera[..., :3], camera[..., 3]/SCALE,
                     torch.from_numpy(np.stack(depths))/SCALE, torch.tensor(focals)/SIDE)
    return Panel(torch.from_numpy(np.stack(images)), truth, np.array(visibility),
                 np.array(axis), np.stack(steps), manifest)


def path_coefficients(geometry: Geometry, axis: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Fit signed travel and turn per path step on the known physical axis."""
    r = geometry.rotation[:, 1:].numpy()
    t = geometry.translation[:, 1:].numpy()
    centers = -np.einsum("bvij,bvi->bvj", r, t)*SCALE
    rows = np.arange(len(axis))
    travel = centers[rows, :, axis]
    turn = np.arctan2(-r[rows, :, axis, 2], r[:, :, 2, 2])
    return np.einsum("bvc,bv->bc", np.stack([travel, turn], -1), steps)/(STEPS @ STEPS)
