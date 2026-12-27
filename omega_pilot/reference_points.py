"""A common anchor ray grid for predicted points at different image resolutions."""

import numpy as np
import torch
from torch.nn import functional as F

from .pretrain_data import PATCH, SIDE


def rays() -> np.ndarray:
    """Normalized image coordinates, pixel centers, principal point at one half."""
    coord = (np.arange(PATCH//2, SIDE, PATCH)+.5)/SIDE-.5
    x, y = np.meshgrid(coord, coord)
    return np.stack((x, y), axis=-1).reshape(-1, 2)


def sample_depth(depth: torch.Tensor) -> torch.Tensor:
    if depth.ndim != 3 or depth.shape[1] != depth.shape[2]:
        raise ValueError("expected square depth images")
    grid = torch.as_tensor(2*rays(), device=depth.device, dtype=depth.dtype)
    grid = grid[None, :, None].expand(len(depth), -1, -1, -1)
    return F.grid_sample(depth[:, None], grid, mode="bilinear", align_corners=False)[:, 0, :, 0]


def pack(z: np.ndarray, focal: np.ndarray) -> np.ndarray:
    values = np.concatenate([z, focal], axis=-1)
    if (z.shape[-1] != len(rays()) or focal.shape[-1] != 2 or
            not np.isfinite(values).all() or (values <= 0).any()):
        raise ValueError("expected positive depths and two focal ratios")
    return values


def points(depth, focal):
    xy = rays()*depth[..., None]/focal[..., None, :]
    return np.concatenate((xy, depth[..., None]), axis=-1)


def losses(prediction: np.ndarray, truth: np.ndarray) -> dict:
    """Fit a single scale in anchor camera coordinates for each predicted cloud."""
    z, f = prediction[..., :-2].astype(float), prediction[..., -2:].astype(float)
    if truth.shape[-1] != len(rays()) or not np.isfinite(truth).all() or (truth <= 0).any():
        raise ValueError("invalid anchor depth")
    pack(z, f)
    target = points(truth.astype(float), np.ones(2))

    def score(focal):
        pred = points(z, focal)
        axes = (-2, -1)
        scale = (pred*target).sum(axis=axes)/(pred*pred).sum(axis=axes)
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("invalid scale fit")
        residual = pred*scale[..., None, None]-target
        return np.linalg.norm(residual, axis=-1).mean(-1), scale

    primary, scale = score(f)
    oracle, _ = score(np.ones(2))
    return dict(point=primary, true_focal=oracle, scale=scale,
                log_focal=np.abs(np.log(f)).mean(-1))
