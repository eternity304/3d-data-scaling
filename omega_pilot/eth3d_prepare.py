"""CPU-only policy freeze, equal-budget head fitting and image preprocessing."""

import json
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .balanced_run import write
from .eth3d_benchmark import digest, frame_map, target_digest
from .rotation import optimizer, readout
from .selection import RANDOM_SEED, SEEDS, batches, policies
from .tda_run import Data, load, reference


def fit_steps(data: Data, choices: np.ndarray, order: np.ndarray, *,
              rate_scale: float = 1.) -> Iterator[Tensor]:
    """Stream independent copies so diagnostics cannot affect subsequent steps."""
    if not np.isfinite(rate_scale) or rate_scale < 0:
        raise ValueError("invalid learning rate multiplier")
    w = data.weights.repeat(len(choices), 1, 1).requires_grad_()
    opt = optimizer(w, "adamw")
    opt.param_groups[0]["lr"] *= rate_scale
    for ids in order:
        idx = torch.from_numpy(choices[:, ids])
        opt.zero_grad(set_to_none=True)
        readout(w, data.x[idx], data.y[idx])[0].mean(1).sum().backward()
        opt.step()
        yield w.detach().clone()


def fit(data: Data, choices: np.ndarray, order: np.ndarray) -> Tensor:
    if not len(order):
        raise ValueError("empty schedule")
    for weights in fit_steps(data, choices, order):
        pass
    return weights


def freeze(cache: Path, archive: Path, out: Path) -> None:
    data, config = load(cache)
    angle = ((data.y.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2).clamp(-1, 1).acos()
    choices = policies(archive, angle.mean(1).numpy())
    spec = dict(choices={m: v.tolist() for m, v in choices.items()},
                schedule={s: batches(s).tolist() for s in SEEDS}, lr=config["lr"],
                random_seed=RANDOM_SEED, train=config["train"], development=digest(archive/"means.npz"))
    write(out/"policies.json", spec)
    selected = np.stack(list(choices.values()))
    updates = torch.stack([fit(data, selected, batches(seed)) for seed in SEEDS])
    # Reproduce one arm through the independent masked training implementation.
    ids = selected[0][batches(SEEDS[0])]
    oracle = reference(data, torch.from_numpy(ids), torch.ones(1, len(data.x), dtype=data.x.dtype))
    torch.testing.assert_close(oracle[0], updates[0, 0], atol=1e-12, rtol=1e-10)
    if not torch.isfinite(updates).all():
        raise ValueError("nonfinite fitted heads")
    torch.save(dict(initial=data.weights, updates=updates), out/"heads.pt")
    print(f"Froze {len(selected)} policies under {len(SEEDS)} schedules", flush=True)


def images(upstream: Path, root: Path, out: Path) -> None:
    from vggt_omega.utils.load_fn import (_balanced_target_shape, _max_size_target_shape,
                                          load_and_preprocess_images)

    panel = json.loads((root/"reference.json").read_text())
    registered = json.loads(Path("research/eth3d-panel.json").read_text())
    for scene, indices in frame_map(upstream).items():
        rows = panel["scenes"][scene]
        if rows != registered["scenes"][scene] or panel["targets"][scene] != registered["targets"][scene]:
            raise ValueError("unregistered inputs")
        if [r["index"] for r in rows] != indices:
            raise ValueError("frame index mismatch")
        paths = []
        for row in rows:
            path = root / row["image"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"changed image {path.name}")
            w, h = row["size"]
            if not (.5 <= h/w <= 2 and _balanced_target_shape(h/w, 416, 16)
                    == _max_size_target_shape(h/w, 512, 16) == (336, 512)):
                raise ValueError("inconsistent preprocessing")
            paths.append(str(path))
        with np.load(root/scene/"targets.npz") as labels:
            poses = labels["poses"]
            if target_digest(poses) != panel["targets"][scene]:
                raise ValueError("camera mismatch")
            np.testing.assert_array_equal(labels["names"], [Path(p).name for p in paths])
        rgb = load_and_preprocess_images(paths, mode="max_size", image_resolution=512, patch_size=16)
        if tuple(rgb.shape) != (10, 3, 336, 512):
            raise ValueError("unexpected preprocessed images")
        torch.save(rgb, out/f"{scene}.pt")
        print(f"Prepared {scene}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs, root, upstream, output = map(Path, sys.argv[1:])
    freeze(runs/"regimes-28370", Path("research/specificity-28405"), output)
    images(upstream, root, output)
    names = ["policies.json", "heads.pt", *[f"{s}.pt" for s in frame_map(upstream)]]
    write(output/"seal.json", {f: digest(output/f) for f in names})
