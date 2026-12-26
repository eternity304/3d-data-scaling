"""Independent checks for the effect of rounded calibration rotations."""

import numpy as np


def orthogonal(poses: np.ndarray) -> np.ndarray:
    """Nearest proper rotations by polar decomposition, retaining translations."""
    result = np.array(poses, dtype=np.float64, copy=True)
    r = result[..., :3, :3]
    if (np.linalg.det(r) <= 0).any():
        raise ValueError("expected right-handed camera matrices")
    u, _, vt = np.linalg.svd(r)
    result[..., :3, :3] = u @ vt
    return result


def rotation_error(poses: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mean relative angle in degrees for a single scene or stack of predictions."""
    if poses.shape[-3] != target.shape[-3] or len(target) < 2 or target.ndim != 3:
        raise ValueError("unaligned scene")
    a, b = np.triu_indices(len(target), k=1)

    def relative(values):
        r = orthogonal(values)[..., :3, :3]
        return r[..., b, :, :] @ r[..., a, :, :].swapaxes(-2, -1)

    delta = relative(poses) @ relative(target).swapaxes(-2, -1)
    sine = np.linalg.norm(delta - delta.swapaxes(-2, -1), axis=(-1, -2))/np.sqrt(8.)
    cosine = (np.trace(delta, axis1=-2, axis2=-1)-1)/2
    return np.degrees(np.arctan2(sine, cosine)).mean(-1)
