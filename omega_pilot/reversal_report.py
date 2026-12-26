"""Offline, layout-paired estimates for the reversal panel and original reference."""

import json
import sys
from pathlib import Path

import numpy as np

from .drone_data import sha
from .factor_report import center_angles
from .omega_diagnostic import pose_errors
from .reversal_frozen import READOUTS
from .reversal_panel import ARMS, DESIGN, GROUPS, SEEDS, comparable
from .reversal_prepare import load_bank
from .stage1_report import resample, summarize

SHAPE = (len(SEEDS), len(GROUPS), len(ARMS), 3)
TRAVEL = np.array(GROUPS)[:, -1]
AXIS = np.asarray(SEEDS) % 2


def paired(values, mask):
    """Equal weight per represented layout. Masks select support observations."""
    if values.shape != mask.shape or len(mask) != len(SEEDS):
        raise ValueError("invalid support mask")
    count = mask.sum((1, 2))
    eligible = count > 0
    if not eligible.any():
        return None
    means = (values*mask).sum((1, 2))[eligible]/count[eligible]
    return summarize(means, resample(AXIS[eligible]))


def scores(predicted, truth):
    if predicted.shape != truth.shape or truth.shape != (len(DESIGN), 4, 3, 4):
        raise ValueError("wrong camera dimensions")
    predicted = predicted.astype(float)
    if not np.isfinite(predicted).all():
        raise ValueError("invalid extrinsics")
    np.testing.assert_allclose(np.linalg.det(predicted[..., :3]), 1, atol=1e-5)
    metrics = np.stack([pose_errors(p, t) for p, t in zip(predicted, truth, strict=True)])
    r, d, _ = np.moveaxis(metrics.reshape(*SHAPE, 3), -1, 0)
    center = center_angles(predicted, truth).reshape(SHAPE)
    return dict(rotation=r, direction=d, center=center)


def passed(metrics, key="direction"):
    x = metrics[key]
    return (np.isfinite(x) & (x <= 15)).astype(float)


def summarize_model(metrics, geometry):
    r, d = metrics["rotation"], metrics["direction"]
    correct = passed(metrics)
    centers = passed(metrics, "center")
    joint = correct*(r <= 2)
    mask = np.ones_like(r[:, :, 0], dtype=bool)
    arms = np.arange(len(ARMS))[None, :]
    travel = TRAVEL[:, None]
    turn = np.where(arms == 1, travel, -travel)

    def group(select):
        a = r[:, select]
        defined = np.isfinite(d[:, select])
        return dict(n=a.size, rotation=float(a.mean()), rotation_pass=int((a <= 2).sum()),
                    direction_pass=int(correct[:, select].sum()), undefined=int((~defined).sum()),
                    center_pass=int(centers[:, select].sum()), joint=int(joint[:, select].sum()),
                    median_direction=float(np.median(d[:, select][defined])) if defined.any() else None)

    groups = {"factorial": group(np.broadcast_to(arms < 2, turn.shape))}
    for i, name in enumerate(ARMS):
        groups[name] = group(np.broadcast_to(arms == i, turn.shape))
    for t in (-1, 1):
        groups[f"travel{t:+}"] = group((travel == t) & (arms < 2))
        for a in (-1, 1):
            groups[f"travel{t:+}_turn{a:+}"] = group((travel == t) & (turn == a) & (arms < 2))

    def compare(other, selection):
        def gap(x):
            return paired(x[:, :, other]-x[:, :, 1], selection)
        return dict(n=int(selection.sum()), layouts=int(selection.any((1, 2)).sum()),
                    direction=gap(correct), center=gap(centers), joint=gap(joint),
                    rotation=gap(r), first_passed=int(correct[:, :, other][selection].sum()),
                    reinforcing_passed=int(correct[:, :, 1][selection].sum()))

    gap = compare(0, mask)
    by_sign = {str(t): compare(0, mask & (TRAVEL[None, :, None] == t)) for t in (-1, 1)}
    positive = all(row["direction"]["mean"] > 0 for row in by_sign.values())
    matched = {str(k): compare(2, comparable(geometry, k)) for k in (5, 10, 20)}
    # Secondary sensitivity check. All three supports must satisfy the same caliper.
    eligible = comparable(geometry)
    full = np.broadcast_to(eligible.all(axis=-1, keepdims=True), eligible.shape)
    return dict(groups=groups, gap=gap, by_travel=by_sign, matched=matched,
                whole_clip=compare(2, full),
                reversal=positive and gap["direction"]["low"] > 0)


def report(folder: Path):
    meta = json.loads((folder/"manifest.json").read_text())
    root = folder.parent/meta["source"]
    if sha(root/"manifest.json") != meta["cache"]:
        raise ValueError("input manifest changed")
    bank = load_bank(root)
    geometry = bank["geometry"].reshape(*SHAPE[:-1], 2, 3, 3)
    outcomes, summaries = {}, {}
    for (key, size, digest), row in zip(READOUTS, meta["files"], strict=True):
        path = folder/f"{key}.npz"
        if (row["name"], row["size"], row["checkpoint"], row["sha256"]) != (
                key, size, digest, sha(path)):
            raise ValueError("wrong checkpoint or changed predictions")
        with np.load(path) as z:
            np.testing.assert_allclose(z["codes"][..., :3], z["poses"][..., 3], atol=1e-6)
            focal = z["intrinsics"][..., (0, 1), (0, 1)]
            np.testing.assert_allclose(size/2/np.tan(z["codes"][..., [8, 7]]/2), focal, rtol=2e-6)
            metrics = scores(z["poses"], bank["poses"])
        outcomes[key] = metrics
        summaries[key] = summarize_model(metrics, geometry)

    def contrast(left, right):
        a, b = outcomes[left], outcomes[right]
        direction = (passed(a)-passed(b))[:, :, :2]
        rotation = (a["rotation"]-b["rotation"])[:, :, :2]
        joint = (passed(a)*(a["rotation"] <= 2)-passed(b)*(b["rotation"] <= 2))[:, :, :2]
        draws = resample(AXIS)
        return dict(direction=summarize(direction, draws), rotation=summarize(rotation, draws),
                    joint=summarize(joint, draws),
                    gap=summarize(direction[:, :, 0]-direction[:, :, 1], draws))

    # Exploratory transitions on identical pixels. Partition by 416px parallax
    # before comparing outcomes, with the depth control excluded.
    def categories(key):
        x = outcomes[key]
        return ((x["rotation"] <= 2).astype(int)*2 + passed(x).astype(int))[:, :, :2]

    repro, original = categories("reproduction"), categories("original_same_pixels")
    angle = geometry[:, :, :2, 0, :, 2]
    cut = float(np.median(angle))
    transitions = dict(order=["neither", "direction_only", "rotation_only", "joint"],
                       median_parallax=cut)
    for name, keep in (("all", angle >= 0), ("low", angle <= cut), ("high", angle > cut)):
        cells = np.bincount(4*repro[keep]+original[keep], minlength=16)
        transitions[name] = cells.reshape(4, 4).tolist()
    mask = comparable(geometry)
    means = geometry.mean(axis=3)
    balance = {arm: means[:, :, i][mask].mean(0).tolist() if mask.any() else None
               for i, arm in enumerate(ARMS)}
    return dict(models=summaries, matched_geometry=balance, transitions=transitions,
                original_minus_reproduction_416=contrast("original_same_pixels", "reproduction"),
                original_512_minus_416=contrast("original", "original_same_pixels"))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
