"""Frozen, calibrated camera controls on an independent 64-pixel panel."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .drone_data import sha
from .oracle_geometry import (degrees, direction_error, essential, pnp, quantize,
                              reconstruction, robust_pnp, visible_pairs, wahba)
from .patch_capture import cosine
from .patch_geometry import XY
from .pretrain_data import SIDE, PATCH
from .pretrain_model import SmallGeometry
from .scene import CameraPath, render
from .stage1_run import ARCHIVE

SEEDS = tuple(range(760000, 760032))
BASELINES = (0., .025, .16, .72)
TURNS = (0., -.145, -.035, .035, .145)
CELLS = (0, 1, 2, 4, 8)
PILOTS = (74001, 74002)
FIELDS = ("ok", "rot", "direction", "inliers", "depth10", "positive", "hit", "pixels")


def views(seed, baseline, turn, side=SIDE, texture_seed=None):
    axis = (1, 0) if seed % 2 == 0 else (0, 1)
    return render(seed, baseline, side, path=CameraPath(axis, turn=turn), texture_seed=texture_seed)


def models(root):
    if sha(root/"results.json") != sha(ARCHIVE):
        raise ValueError("wrong training run")
    result = {}
    for arm in json.loads(ARCHIVE.read_text())["arms"]:
        if arm["size"] == 2000:
            check = arm["checks"][-1]
            f = root/check["path"]
            if check["step"] != 1000 or sha(f) != check["sha256"]:
                raise ValueError("wrong final state")
            model = SmallGeometry().eval().requires_grad_(False)
            model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True)["model"])
            result[arm["seed"]] = model
    if set(result) != set(PILOTS):
        raise ValueError("missing pilot")
    return result


def matches(batch, pilots):
    rgb = torch.from_numpy(np.stack([v.rgb for v in batch]))
    rgb = (rgb*255).round()/255
    x = F.unfold(rgb.flatten(0, 1)*2-1, PATCH, stride=PATCH)
    descriptors = {"rgb": x.transpose(1, 2).reshape(len(batch), 4, len(XY), -1)}
    for seed, model in pilots.items():
        captured = []
        hook = model.norm.register_forward_hook(lambda _, inputs, out: captured.append(out))
        try:
            model(rgb)
        finally:
            hook.remove()
        descriptors[str(seed)] = captured[0][:, 3:].reshape(len(batch), 4, len(XY), -1)
    return {key: XY[cosine(desc).argmax(-1).numpy()]*PATCH+PATCH//2+.5-SIDE/2
            for key, desc in descriptors.items()}


def score(sol, truth, pairs, dest, triangulate=False):
    target = quantize(pairs.support, PATCH, SIDE)
    hit = np.mean((quantize(dest, PATCH, SIDE) == target).all(1)) if len(dest) else np.nan
    error = np.linalg.norm(dest-pairs.support, axis=1).mean() if len(dest) else np.nan
    if sol is None:
        return 0, np.nan, np.nan, 0, np.nan, np.nan, hit, error
    rotation = degrees(sol.rotation @ truth[:, :3].T)
    direction = direction_error(sol.translation, truth[:, 3])
    depth = reconstruction(pairs, dest, sol, np.linalg.norm(truth[:, 3])) if triangulate else (
        np.nan, np.nan)
    return 1, rotation, direction, sol.valid, *depth, hit, error


def compare(v, support, candidates, key):
    import cv2

    pairs = visible_pairs(v, support, PATCH)
    truth = v.poses[support]
    travel = np.linalg.norm(truth[:, 3])
    rows = []
    for cell in CELLS:
        dest = quantize(pairs.support, cell, SIDE) if cell else pairs.support
        rows.append(score(pnp(pairs, dest), truth, pairs, dest))
        cv2.setRNGSeed(key)
        moving = bool(travel > 1.e-10)
        calibrated = essential(pairs, dest, cell) if moving else wahba(pairs, dest)
        rows.append(score(calibrated, truth, pairs, dest, moving))
    patch = quantize(pairs.support, PATCH, SIDE)
    for dest in (patch, *[x[pairs.ids] for x in candidates]):
        cv2.setRNGSeed(key)
        rows.append(score(robust_pnp(pairs, dest, PATCH/np.sqrt(2)), truth, pairs, dest))
    return [len(pairs.ids), travel, degrees(truth[:, :3]), len(np.unique(patch, axis=0))], rows


@torch.inference_mode()
def run(root: Path, out: Path):
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    pilots = models(root)
    config = list(product(BASELINES, TURNS))
    names = [f"{solver}_{cell}" for cell in CELLS for solver in ("pnp", "rays")]
    names += ["robust_oracle", "robust_rgb", *[f"robust_{s}" for s in PILOTS]]
    metrics, design = [], []
    for seed in SEEDS:
        batch = [views(seed, b, t) for b, t in config]
        proposals = matches(batch, pilots)
        for i, clip in enumerate(batch):
            for j in range(1, 4):
                targets = [proposals[k][i, j-1] for k in ("rgb", *map(str, PILOTS))]
                meta, values = compare(clip, j, targets, seed*100 + i*3+j)
                design.append([seed, *config[i], j, *meta])
                metrics.append(values)
        print(seed, len(metrics), flush=True)
    file = out/"oracle.npz"
    np.savez_compressed(file, design=design, metrics=metrics)
    record = dict(sha256=sha(file), seeds=SEEDS, baseline=BASELINES, turn=TURNS, cells=CELLS,
                  side=SIDE, patch=PATCH, methods=names, fields=FIELDS, source=root.name,
                  design=["seed", "baseline", "turn", "support", "visible", "travel", "identity",
                          "distinct_cells"], pilot_manifest=sha(ARCHIVE), cv2=cv2.__version__,
                  numpy=np.__version__, torch=torch.__version__)
    (out/"design.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
