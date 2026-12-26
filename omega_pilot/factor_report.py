"""Paired camera responses with all non-intervened factors balanced within layout."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .factor_gate import load_bank
from .factor_panel import CONDITIONS, DESIGN, PATCH, SEEDS, SIZE, signed_gain
from .factor_prepare import errors, estimate
from .omega_diagnostic import WEIGHTS_SHA, relative_poses
from .oracle_geometry import Pairs, degrees, direction_error
from .scene import project
from .stage1_report import resample, summarize


def recover_points(depth, pose, focal):
    """Rebuild the exact visible oracle pairs from each saved sparse anchor depth."""
    grid = np.arange(PATCH//2, SIZE, PATCH)+.5-SIZE/2
    ids = np.flatnonzero(depth > 0)
    uv = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)[ids]
    xyz = np.column_stack((uv/focal, np.ones(len(ids))))*depth[ids, None]
    support = project(xyz, pose, focal)[:, :2]
    return Pairs(ids, xyz, uv, support, focal)


def center_angles(predicted, truth):
    """Travel directions from camera centers, expressed in each anchor frame."""
    def vectors(poses):
        r, t = poses[..., :3], poses[..., 3:]
        centers = -(r.swapaxes(-1, -2) @ t)
        offsets = centers[..., 1:, :, :] - centers[..., :1, :, :]
        return (r[..., :1, :, :] @ offsets)[..., 0]

    a, b = vectors(predicted), vectors(truth)
    magnitude = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    cosine = np.divide((a*b).sum(-1), magnitude,
                       out=np.full_like(magnitude, np.nan), where=magnitude > 1e-12)
    return np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))


def readouts(folder: Path):
    meta = json.loads((folder/"manifest.json").read_text())
    source = folder.parent/meta["source"]
    path = folder/"predictions.npz"
    if (sha(path) != meta["sha256"] or sha(source/"manifest.json") != meta["cache"] or
            meta["checkpoint"] != WEIGHTS_SHA or meta["modes"] != ["intact", "swap"]):
        raise ValueError("unexpected panel or model")
    bank = load_bank(source)
    with np.load(path) as data:
        poses = data["poses"].astype(float).reshape(len(DESIGN), 2, 4, 3, 4)
        focal = data["cameras"].astype(float).reshape(len(DESIGN), 2, 4, 3, 3)
        focal = focal[..., (0, 1), (0, 1)]
        fov = data["codes"].reshape(len(DESIGN), 2, 4, 9)[..., [8, 7]]
        np.testing.assert_allclose(SIZE/2/np.tan(fov/2), focal, rtol=2e-6)
    if not np.isfinite(focal).all() or np.any(focal <= 0) or not np.isfinite(poses).all():
        raise ValueError("invalid predictions")
    rows = []
    for i, (_, _, _, _, ratio) in enumerate(DESIGN):
        for mode in range(2):
            f = focal[i, mode]
            predicted = relative_poses(poses[i, mode])
            for j in range(1, 4):
                p, t = predicted[j], bank["poses"][i, j]
                r = degrees(p[:, :3] @ t[:, :3].T)
                d = direction_error(p[:, 3], t[:, 3])
                gain = signed_gain(p[:, :3], t[:, :3])
                pairs = recover_points(bank["visible_z"][3*i+j-1], t, SIZE*ratio)
                calibrated = errors(estimate(pairs, f[0], f[j]), t)
                rows.append([r, d, gain, degrees(t[:, :3]), *calibrated])
    shape = (len(SEEDS), len(CONDITIONS), 2)
    centers = center_angles(poses, bank["poses"][:, None]).reshape(*shape, 3)
    scores = np.asarray(rows).reshape(*shape, 3, 7)
    return np.concatenate((scores, centers[..., None]), axis=-1), focal.reshape(*shape, 4, 2)


def describe(scores, lenses, mask, mode):
    r, d, gain, identity, cr, cd, cg, center = np.moveaxis(scores[:, mask, mode], -1, 0)
    b, _, _, ratio = np.asarray(CONDITIONS)[mask].T
    moving = np.broadcast_to(b[None, :, None] > 0, r.shape)
    f = lenses[:, mask, mode]
    bias = f/(SIZE*ratio[None, :, None, None])-1
    passed = (r <= 2) & (~moving | (d <= 15))
    check = (cr <= 2) & (~moving | (cd <= 15))
    valid = np.isfinite(cr)
    return dict(n=r.size, rotation=float(r.mean()), identity=float(identity.mean()),
                fractional=float((r/identity).mean()), gain=float(gain.mean()),
                rotation_pass=int((r <= 2).sum()), joint=int(passed.sum()),
                moving=int(moving.sum()), direction_pass=int((d[moving] <= 15).sum()),
                undefined=int((~np.isfinite(d[moving])).sum()),
                center_pass=int((center[moving] <= 15).sum()),
                focal_ratio=float(f.mean()/SIZE), focal_bias=float(bias.mean()),
                focal_mape=float(np.abs(bias).mean()), solver_pass=int(check.sum()),
                solver_missing=int((~valid).sum()),
                solver_rotation=float(cr[valid].mean()) if valid.any() else None,
                solver_gain=float(cg[valid].mean()) if valid.any() else None)


def report(scores, lenses):
    b, mag, sign, lens = np.asarray(CONDITIONS).T
    draws = resample(np.asarray(SEEDS) % 2)
    factors = dict(magnitude=(mag == .145, mag == .035), sign=(sign > 0, sign < 0),
                   baseline=(b == .72, b == .16), lens=(lens == 1.2, lens == .85))
    extras = dict(narrow_zero=(b == .16, b == 0), wide_zero=(b == .72, b == 0))
    masks = dict(all=b >= 0, moving=b > 0, pure=b == 0, narrow=b == .16, wide=b == .72,
                 small=mag == .035, large=mag == .145, positive=sign > 0, negative=sign < 0,
                 short=lens == .85, long=lens == 1.2)
    for key in ("pure", "narrow", "wide"):
        group = masks[key]
        for name in ("sign", "magnitude", "lens"):
            extras[key+"_"+name] = tuple(m & group for m in factors[name])
        for name in ("small", "large", "positive", "negative"):
            masks[key+"_"+name] = group & masks[name]

    def change(values, pair):
        hi, lo = pair
        return summarize(values[:, hi].mean((1, 2))-values[:, lo].mean((1, 2)), draws)

    def compare(mode):
        r = scores[:, :, mode, :, 0]
        metrics = dict(rotation=r, gain=scores[:, :, mode, :, 2],
                       fractional=r/scores[:, :, mode, :, 3])
        comparisons = {name: {field: change(values, pair) for field, values in metrics.items()}
                       for name, pair in {**factors, **extras}.items()}
        return dict(contrasts=comparisons,
                    groups={name: describe(scores, lenses, mask, mode) for name, mask in masks.items()},
                    cells=[dict(condition=row, **describe(scores, lenses, np.arange(len(b)) == i, mode))
                           for i, row in enumerate(CONDITIONS)])

    # Secondary sign contrasts and independent camera-center convention.
    sign_pair = ((sign > 0) & (b > 0), (sign < 0) & (b > 0))
    checks = {}
    for i, key in ((1, "translation"), (7, "center")):
        angles = scores[:, :, 0, :, i]
        checks[key] = change((angles <= 15).astype(float), sign_pair)
    checks["lens_response"] = change(lenses[:, :, 0].mean(-1)/SIZE, factors["lens"])
    return dict(intact=compare(0), swap=compare(1), secondary=checks,
                rotation_swap_minus_intact=summarize(scores[:, :, 1, :, 0]-scores[:, :, 0, :, 0], draws))


if __name__ == "__main__":
    import cv2

    cv2.setNumThreads(1)
    print(json.dumps(report(*readouts(Path(sys.argv[1]))), indent=2, allow_nan=False))
