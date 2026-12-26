"""Numerical diagnostic entry point. Only the explicit inference job runs this module."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .drone_data import sha
from .omega_diagnostic import (BINS, LAYERS, METRICS, PATCH, SIDE, WEIGHTS_SHA, load_frozen,
                               measure, observe, pose_errors)
from .omega_prepare import CONDITIONS, SCENES, inputs
from .stage1_report import resample, summarize


def verified_cache(source: Path):
    design = source/"design.json"
    archive = Path(__file__).resolve().parents[1]/"research"/"omega-prepare-28531"
    if sha(design) != sha(archive/"design.json"):
        raise ValueError("cache differs from archived design")
    meta = json.loads(design.read_text())
    if (meta["checkpoint"], meta["side"], meta["patch"], tuple(meta["layers"])) != (
            WEIGHTS_SHA, SIDE, PATCH, LAYERS):
        raise ValueError("wrong checkpoint or feature schema")
    spec = [(s, b, a) for s in SCENES for b, a in CONDITIONS]
    if len(meta["files"]) != len(spec) or sha(source/"controls.npz") != meta["controls"]:
        raise ValueError("incomplete control bank")
    for i, (entry, expected) in enumerate(zip(meta["files"], spec, strict=True)):
        if (entry["seed"], entry["baseline"], entry["turn"]) != expected:
            raise ValueError("wrong panel order")
        path = source/f"clip-{i:03}.npz"
        if entry["name"] != path.name or sha(path) != entry["sha256"]:
            raise ValueError("changed clip")
    with np.load(source/"controls.npz") as z:
        return meta, z["counts"], z["rgb"]


def summarize_runs(totals, counts, errors):
    """Rows are scene × motion × appearance. Aggregate queries within a layout first."""
    n, k = len(SCENES), len(CONDITIONS)
    draws = resample(np.asarray(SCENES) % 2)
    denom = counts.reshape(n, k, len(BINS)).sum(1)
    if (denom <= 0).any():
        raise ValueError("empty layout bin")
    values = totals.reshape(n, k, 2, len(LAYERS)+1, len(BINS), len(METRICS)).sum(1)
    values = values/denom[:, None, None, :, None]
    means = values.mean(0)
    gap = values[:, 0, -1, -1, 0]-values[:, 1, -1, -1, 0]
    camera = errors.reshape(n, k, 2, 3, 3)
    if not np.isfinite(camera[..., [0, 2]]).all():
        raise ValueError("invalid rotation")
    poses = {}
    moving = np.array([b > 0 for b, _ in CONDITIONS])
    for name, mask in (("mixed", moving), ("pure_rotation", ~moving)):
        for mode, label in enumerate(("intact", "swap")):
            r, t, stationary = np.moveaxis(camera[:, mask, mode], -1, 0)
            success = r <= 2
            stats = dict(rotation=summarize(r, draws), stationary=summarize(stationary, draws),
                         rotation_delta=summarize(r-stationary, draws))
            if name == "mixed":
                valid = np.isfinite(t)
                success &= valid & (t <= 15)
                stats.update(undefined=int((~valid).sum()),
                             direction_median=float(np.median(t[valid])) if valid.any() else None)
            stats["success"] = summarize(success.astype(float), draws)
            poses[name+"_"+label] = stats
    return dict(layers=("rgb", *LAYERS), bins=BINS, metrics=METRICS, modes=("intact", "swap"),
                retrieval=means.tolist(), primary_gap=summarize(gap, draws), poses=poses)


@torch.inference_mode()
def run(source: Path, checkpoint: Path, dest: Path):
    from vggt_omega.utils.pose_enc import encoding_to_camera

    start = monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(530)
    manifest, counts, rgb = verified_cache(source)
    model = load_frozen(checkpoint, shapes_only=False)
    totals, errors = [], []
    for i, row in enumerate(manifest["files"]):
        with np.load(source/row["name"]) as data:
            for mode in (0, 1):
                tokens, pose = observe(model, inputs(data, mode).cuda())
                extrinsics, _ = encoding_to_camera(pose.float(), (SIDE, SIDE), build_intrinsics=False)
                errors.append(pose_errors(extrinsics[0].cpu().numpy(), data["truth"]))
                stats, n = measure(tokens, data["labels"], data["xy"])
                np.testing.assert_array_equal(n, counts[i])
                totals.append(np.concatenate([rgb[i, mode, None], stats]))
                del tokens
        if (i+1) % 10 == 0:
            print(i+1, "pairs completed", round(monotonic()-start, 2), flush=True)
    totals, errors = np.stack(totals), np.stack(errors)
    result = summarize_runs(totals, counts, errors)
    np.savez_compressed(dest/"diagnostic.npz", totals=totals, counts=counts, errors=errors)
    result.update(cache=sha(source/"design.json"), source=source.name, checkpoint=WEIGHTS_SHA,
                  measurements=sha(dest/"diagnostic.npz"), torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), seed=530,
                  elapsed=monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    (dest/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
