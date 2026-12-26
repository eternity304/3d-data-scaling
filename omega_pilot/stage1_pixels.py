"""Renderer-specific positive control using only the four quantized images."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .stage1_panel import GRID, SEEDS, STEPS, panel
from .stage1_report import direction, resample, summarize


def unique_pixels(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Discard repeated colors within each view. Coordinates are pixel centers."""
    if rgb.dtype != np.uint8 or rgb.shape[0] != 3:
        raise ValueError("expected uint8 CHW RGB")
    r, g, b = rgb.astype(np.uint32)
    colors, first, counts = np.unique((r << 16) + (g << 8) + b,
                                       return_index=True, return_counts=True)
    keep = counts == 1
    y, x = np.unravel_index(first[keep], r.shape)
    coords = np.stack([x, y], -1)+.5-np.array(r.shape[::-1])/2
    return colors[keep], coords


def estimate(anchor: np.ndarray, support: np.ndarray, f: float) -> tuple:
    """Horizontal motion, or vertical after swapping axes. No ground-truth focal."""
    u, v = anchor.T
    p, q = support.T
    # Transverse displacement is independent of lateral translation after conditioning
    # on the observed support coordinate. Reject gross mismatches before regression.
    reliable = np.abs(q-v) <= 6
    slope = np.column_stack([v, -v*p/f])
    for _ in range(2):
        if reliable.sum() < 12:
            return 0., 0., 0., 0
        coeff = np.linalg.lstsq(slope[reliable], (q-v)[reliable], rcond=None)[0]
        reliable = np.abs(q-v-slope @ coeff) <= 1.5
    if reliable.sum() < 12:
        return 0., 0., 0., 0
    sine = np.clip(coeff[1], -.3, .3)
    cosine = np.sqrt(1-sine*sine)
    corrected = (cosine*p+f*sine)/(cosine-sine*p/f)
    return (np.median((u-p)[reliable]), np.median((u-corrected)[reliable]),
            np.arcsin(sine), int(reliable.sum()))


def signals(rgb: np.ndarray) -> np.ndarray:
    """Measure both axes independently before consulting the evaluation axis."""
    colors, xy = unique_pixels(rgb[0])
    measurements = []
    for view in rgb[1:]:
        target, uv = unique_pixels(view)
        _, a, b = np.intersect1d(colors, target, assume_unique=True, return_indices=True)
        measurements.append([estimate(xy[a, ::s], uv[b, ::s], rgb.shape[-1]) for s in (1, -1)])
    return np.array(measurements)


def run(source: Path, dest: Path):
    data = panel()
    with np.load(source/"measurements.npz") as values:
        truth = values["truth"].reshape(-1, *GRID, 2)
        if not np.array_equal(values["axis"], data.axis) or not np.array_equal(
                values["visibility"], data.visibility):
            raise ValueError("panel mismatch")
    raw = np.stack([signals(rgb) for rgb in data.rgb.numpy()])
    matches = raw[np.arange(len(raw)), :, data.axis]
    paths = np.einsum("bvc,bv->bc", matches[:, :, :3], data.steps)/(STEPS @ STEPS)
    paths = paths.reshape(len(SEEDS), *GRID, 3)
    indices = resample(data.axis.reshape(len(SEEDS), -1)[:, 0])
    counts = matches[..., 3]
    results = dict(unsupported=int((counts == 0).sum()), pairs=int(counts.size),
                   median_matches=float(np.median(counts)), source=sha(source/"measurements.npz"))
    for name, i, j in (("flow_travel", 0, 0), ("flow_turn", 0, 1),
                       ("travel", 1, 0), ("turn", 2, 1)):
        v = direction(paths[..., i], truth[..., j], 3+j)
        results[name] = {k: summarize(v[k], indices) for k in ("order", "sign")}
    np.savez_compressed(dest/"pixel-paths.npz", paths=paths, counts=counts)
    (dest/"pixels.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
