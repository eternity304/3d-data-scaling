"""Paired development inputs for the controlled loss of image detail."""

import numpy as np
import torch
from torch.nn import functional as F

from .omega_diagnostic import FRAMES, SIDE
from .pretrain_data import SIDE as LOW_SIDE

LAYOUTS = tuple(range(881000, 881016))
INPUTS = ("native", "antialiased64")
FILTER = dict(mode="bilinear", align_corners=False, antialias=True)


def downsample(rgb: np.ndarray) -> np.ndarray:
    """Keep fractional intensities on the 0–255 scale expected by predict()."""
    if rgb.dtype != np.uint8 or rgb.shape[1:] != (FRAMES, 3, SIDE, SIDE):
        raise ValueError("expected uint8 native clips")
    images = torch.from_numpy(rgb).flatten(0, 1).float()
    low = F.interpolate(images, size=(LOW_SIDE, LOW_SIDE), **FILTER)
    low = low.unflatten(0, (len(rgb), FRAMES))
    if not torch.equal(low[:, 0], low[:1, 0].expand_as(low[:, 0])):
        raise ValueError("downsampling changed the fixed anchor")
    return low.numpy()
