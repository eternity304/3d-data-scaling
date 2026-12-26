"""CPU-only native rendering and strict structural preflight for VGGT-Ω."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .drone_data import sha
from .omega_diagnostic import (BINS, COUNT, FRAMES, LAYERS, METRICS, PATCH, SIDE, WEIGHTS_SHA,
                               load_frozen, measure, observe)
from .oracle_geometry import visible_pairs
from .oracle_run import SEEDS, views
from .patch_geometry import labels

SCENES = SEEDS[:16]
CONDITIONS = ((.16, .035), (.16, -.145), (.72, .035), (.72, -.145), (0., .145))


def prepare_clip(seed: int, baseline: float, turn: float):
    scene = views(seed, baseline, turn, SIDE)
    alternate = views(seed, baseline, turn, SIDE, texture_seed=seed+100000)
    if not (np.array_equal(scene.depth, alternate.depth) and
            np.array_equal(scene.poses, alternate.poses) and scene.focal == alternate.focal):
        raise ValueError("texture intervention changed geometry")
    rgb = np.rint(scene.rgb*255).astype(np.uint8)
    swap = np.rint(alternate.rgb[1:]*255).astype(np.uint8)
    if np.array_equal(swap, rgb[1:]):
        raise ValueError("unchanged texture")
    targets = labels(scene, np.arange(FRAMES), patch=PATCH)
    xy = np.zeros((FRAMES-1, COUNT, 2))
    for index in range(1, FRAMES):
        p = visible_pairs(scene, index, PATCH)
        valid = np.flatnonzero(targets[index-1, :, 0] >= 0)
        np.testing.assert_array_equal(valid, p.ids)
        xy[index-1, valid] = p.support
        u, v = np.floor((p.support+SIDE/2)/PATCH).astype(int).T
        np.testing.assert_array_equal(v*(SIDE//PATCH)+u, targets[index-1, valid, 0])
    return dict(rgb=rgb, swap=swap, labels=targets, xy=xy, truth=scene.poses)


def inputs(clip, mismatch):
    x = clip["rgb"]
    if mismatch:
        x = np.concatenate([x[:1], clip["swap"]])
    return torch.from_numpy(np.ascontiguousarray(x)).float()/255


@torch.inference_mode()
def prepare(checkpoint: Path, dest: Path):
    torch.set_num_threads(1)
    model = load_frozen(checkpoint, shapes_only=True)
    with torch.device("meta"):
        features, pose = observe(model, torch.empty(FRAMES, 3, SIDE, SIDE))
    layout = {k: list(x.shape) for k, x in features.items()}
    if tuple(features) != LAYERS:
        raise ValueError("unexpected layer ordering")
    print("Strict checkpoint and shape check passed", layout, flush=True)
    files, controls, counts = [], [], []
    for seed in SCENES:
        for baseline, turn in CONDITIONS:
            clip = prepare_clip(seed, baseline, turn)
            file = dest/f"clip-{len(files):03}.npz"
            np.savez(file, **clip)
            files.append(dict(seed=seed, baseline=baseline, turn=turn, name=file.name, sha256=sha(file)))
            modes = []
            for mismatch in (False, True):
                patches = F.unfold(inputs(clip, mismatch)*2-1, PATCH, stride=PATCH)
                descriptors = patches.transpose(1, 2).unsqueeze(0)
                stats, n = measure({"rgb": descriptors}, clip["labels"], clip["xy"])
                modes.append(stats[0])
            controls.append(modes)
            counts.append(n)
        print("Prepared", seed, flush=True)
    controls = np.stack(controls)
    counts = np.stack(counts)
    if (counts.reshape(len(SCENES), -1, len(BINS)).sum(1) == 0).any():
        raise ValueError("empty layout bin")
    np.savez_compressed(dest/"controls.npz", rgb=controls, counts=counts)
    manifest = dict(checkpoint=WEIGHTS_SHA, side=SIDE, patch=PATCH, scenes=SCENES,
                    conditions=CONDITIONS, metrics=METRICS, bins=BINS, layers=layout,
                    pose_shape=list(pose.shape), parameters=sum(p.numel() for p in model.parameters()),
                    files=files, controls=sha(dest/"controls.npz"), torch=torch.__version__,
                    numpy=np.__version__, numeric_model_inference=False)
    (dest/"design.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
