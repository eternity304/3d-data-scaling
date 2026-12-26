"""Matched synthetic camera interventions for the frozen Ω diagnostic."""

from itertools import product

import numpy as np

from .scene import CameraPath, render

SEEDS = tuple(range(770000, 770016))
BASELINES = (0., .16, .72)
MAGNITUDES = (.035, .145)
SIGNS = (-1, 1)
LENSES = (.85, 1.20)
SIZE = 416
PATCH = 16
CONDITIONS = tuple(product(BASELINES, MAGNITUDES, SIGNS, LENSES))
DESIGN = np.array([(seed, *row) for seed in SEEDS for row in CONDITIONS])


def clip(seed, baseline, magnitude, sign, ratio, *, size=SIZE):
    axis = (0, 1) if seed % 2 else (1, 0)
    path = CameraPath(axis, turn=sign*magnitude)
    views = render(seed, baseline, size, path=path, focal_ratio=ratio)
    alternate = render(seed, baseline, size, path=path, focal_ratio=ratio,
                       texture_seed=seed+100000)
    np.testing.assert_array_equal(views.poses, alternate.poses)
    np.testing.assert_array_equal(views.depth, alternate.depth)
    return views, alternate.rgb[1:]


def signed_gain(predicted, target):
    """Closest twist around the true rotation axis divided by the true angle."""
    skew = target-target.T
    axis = skew[[2, 0, 1], [1, 2, 0]]
    length = np.linalg.norm(axis)
    if length < 1e-10:
        raise ValueError("need a nondegenerate reference turn")
    axis /= length
    angle = np.arctan2(length, np.trace(target)-1)
    delta = predicted-predicted.T
    sine = axis @ delta[[2, 0, 1], [1, 2, 0]]
    cosine = np.trace(predicted)-axis @ predicted @ axis
    return float(np.arctan2(sine, cosine)/angle)
