"""CPU-only paired diagnostic on the archived development panels."""

import json
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .balanced_run import write
from .dose import (ALPHAS, NULL_SEED, RATES, STEPS, Panel, check_directions, directional,
                   gradients, lengths, match, measure)
from .eth3d import SHA256, WINDOWS
from .eth3d_benchmark import REFERENCE, digest, target_digest
from .eth3d_prepare import fit_steps
from .pose_audit import orthogonal
from .selection import SEEDS, batches
from .specificity import design
from .specificity_run import inputs
from .tda_run import Data, gradient_matrix


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def panels_for(root: Path, data: Data, audit: dict) -> tuple[Panel, ...]:
    synthetic = Panel.anchored(data.qx, data.qy)
    folder = root/"runs/motion-28374"
    for expected, row in zip(WINDOWS, load(folder/"inputs-real.json")["views"], strict=True):
        if tuple(row["indices"]) != expected or row["archive_sha256"] != SHA256:
            raise ValueError("unexpected SLAM window")
    clip = torch.load(folder/"cache-real.pt", weights_only=True, map_location="cpu")
    torch.testing.assert_close(clip["weights"].double(), data.weights, rtol=0, atol=0)
    slam = Panel.anchored(clip["features"].double(), clip["target"].double())
    features, targets = [], []
    for scene in REFERENCE:
        path = root/"runs"/audit["extract"]/f"{scene}.pt"
        cache = torch.load(path, weights_only=True, map_location="cpu")
        torch.testing.assert_close(cache["weights"].double(), data.weights, rtol=0, atol=0)
        with np.load(root/"datasets/eth3d-omega"/scene/"targets.npz") as source:
            poses = source["poses"]
        if target_digest(poses) != audit["targets"][scene]:
            raise ValueError("unexpected camera target")
        features.append(cache["x"].double())
        targets.append(torch.from_numpy(orthogonal(poses)[:, :3, :3]))
    return synthetic, slam, Panel(torch.stack(features), torch.stack(targets))


def run(root: Path, archive: Path, output: Path) -> None:
    start = monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir()
    data = inputs(root/"runs", design())
    audit, seal = load(archive/"audit.json"), load(archive/"seal.json")
    panels = panels_for(root, data, audit)
    path = root/"runs"/audit["prepare"]/"heads.pt"
    if (digest(path) != seal["heads.pt"] or digest(archive/"policies.json") != audit["policies"]
            or digest(archive/"metrics.npz") != audit["scores"]):
        raise ValueError("unverified prior run")
    prior = torch.load(path, weights_only=True, map_location="cpu")
    w = data.weights
    torch.testing.assert_close(w, prior["initial"], rtol=0, atol=0)
    spec = load(archive/"policies.json")
    names = list(spec["choices"])
    choices = np.array(list(spec["choices"].values()))
    with np.load(archive/"metrics.npz") as metrics:
        np.testing.assert_array_equal(metrics["policies"], names)
        np.testing.assert_array_equal(metrics["seeds"], SEEDS)
        previous = metrics["values"][..., 4].transpose(1, 2, 0)
        baseline = metrics["initial"][:, 4]

    delta = prior["updates"] - w
    ref = lengths(delta.flatten(0, 1)).quantile(.5)
    grads = gradients(panels, w)
    g = gradient_matrix(w, data.x, data.y).reshape(len(data.x), *w.shape)
    full_descent = -g[choices].mean(1)
    columns = ("synthetic", "clip", *REFERENCE)
    finite_error = check_directions(panels, w, delta[0, :4], grads)
    base = measure(panels, w[None])[0]
    np.testing.assert_allclose(base[2:].numpy(), baseline, atol=1e-8, rtol=0)
    generator = torch.Generator().manual_seed(NULL_SEED)
    write(output/"design.json", dict(source=audit, alphas=ALPHAS, steps=STEPS, rates=RATES,
          columns=columns, policies=names, seeds=SEEDS, null_seed=NULL_SEED,
          reference_norm=float(ref), initial_norm=float(w.norm()), finite_error=finite_error,
          evaluation_gradient_norm=lengths(grads).tolist(), fit_gradient_norm=lengths(full_descent).tolist()))
    results = []
    for i, seed in enumerate(SEEDS):
        order = batches(seed)
        np.testing.assert_array_equal(order, spec["schedule"][str(seed)])
        d = delta[i]
        rnd = torch.randn(d.shape, generator=generator, dtype=w.dtype)
        null = match(rnd, lengths(d))
        fixed = match(d, ref)
        row = dict(line=torch.stack([measure(panels, w + a*d) for a in ALPHAS]),
                   matched=torch.stack([measure(panels, w + a*fixed) for a in (.01, 1.)]),
                   null=torch.stack([measure(panels, w + a*null) for a in (.01, 1.)]),
                   slopes=directional(grads, d), norm=lengths(d))
        np.testing.assert_allclose(row["line"][-1, :, 2:].numpy(), previous[i], atol=1e-8, rtol=0)
        for r, rate in enumerate(RATES):
            points, norms = [], []
            for step, weights in enumerate(fit_steps(data, choices, order, rate_scale=rate), 1):
                if step == 1:
                    row[f"slope_{r}"] = directional(grads, weights-w)
                if step in STEPS:
                    points.append(measure(panels, weights))
                    norms.append(lengths(weights-w))
            if r == 0:
                torch.testing.assert_close(weights, prior["updates"][i], rtol=1e-10, atol=1e-12)
            row[f"steps_{r}"] = torch.stack(points)
            row[f"norm_{r}"] = torch.stack(norms)
        results.append(row)
        print(f"Verified schedule {seed} at {monotonic()-start:.1f}s", flush=True)
    arrays = {k: torch.stack([row[k] for row in results]).numpy() for k in results[0]}
    arrays.update(initial=base.numpy(), full_slope=directional(grads, full_descent).numpy())
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("nonfinite path")
    np.savez_compressed(output/"curves.npz", **arrays)
    write(output/"complete.json", dict(seconds=monotonic()-start,
          hashes={k: digest(output/k) for k in ("design.json", "curves.npz")}))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path("research/eth3d-28417"), Path(sys.argv[2]))
