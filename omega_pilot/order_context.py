"""Row-wise substitutions in the optimizer derivative. No model fitting."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .order_diagnostic import evaluate, reconstruction
from .order_panel import HELD_OUT, archive, centered, interaction
from .order_response import coefficients, predict, project


def restore_rows(background: np.ndarray, replacement: np.ndarray) -> np.ndarray:
    """Row t uses background gradients except for replacement[t] at t.

    For step s >= t, propagate the changes to the linear and squared moments
    with coefficients a[s,t] and b[s,t]. Only column t of each Jacobian is needed.
    """
    if background.shape != replacement.shape or background.ndim != 2:
        raise ValueError("expected aligned batch gradient arrays")
    steps = len(background)
    a, b = coefficients(steps, .9), coefficients(steps, .999)
    m, v = a @ background, b @ (background**2)
    result = np.empty_like(m)
    for t, (old, new) in enumerate(zip(background, replacement, strict=True)):
        u, w = a[t:, t, None], b[t:, t, None]
        mu = m[t:] + u*(new-old)
        second = v[t:] - w*old**2 + w*new**2
        if t == 0:
            mu[0], second[0] = new, new**2
        rms = np.sqrt(np.maximum(second, 0))
        denom = rms + 1e-8
        scaled = np.divide(mu, rms, out=np.zeros_like(mu), where=rms > 0)
        result[t] = (u / denom - w * new * scaled / denom**2).sum(0)
    return result


def substitutions(grad: np.ndarray, schedules: np.ndarray, wide: np.ndarray) -> dict:
    if not wide.any() or wide.all() or wide.dtype != bool:
        raise ValueError("need both baselines")
    mean = grad.mean(0)
    if not np.any(mean):
        raise ValueError("undefined global direction")
    axis = mean / np.linalg.norm(mean)
    narrow_grad, wide_grad = grad[~wide].mean(0), grad[wide].mean(0)
    batches = np.stack([grad[s].mean(1) for s in schedules])
    count = wide[schedules].mean(2, keepdims=True)
    by_count = narrow_grad*(1-count) + wide_grad*count
    along_axis = (batches @ axis)[..., None] * axis
    candidates = dict(immediate=batches, count=by_count, parallel=along_axis)
    controls = {name: np.zeros_like(batches) for name in (*candidates, "other_steps")}
    for i, actual in enumerate(batches):
        for j, donor in enumerate(batches):
            if i == j:
                continue
            for name, value in candidates.items():
                controls[name][i] += restore_rows(donor, value[i]) / (len(batches)-1)
            controls["other_steps"][i] += restore_rows(actual, donor) / (len(batches)-1)
    return controls


def sensitivity(actual: np.ndarray, predicted: np.ndarray) -> dict:
    pairwise, drop = {}, {}
    for i, j in combinations(range(len(actual)), 2):
        pairwise[f"{HELD_OUT[i]}-{HELD_OUT[j]}"] = reconstruction(
            centered(predicted)[i]-centered(predicted)[j],
            centered(actual)[i]-centered(actual)[j])
    for i, seed in enumerate(HELD_OUT):
        drop[str(seed)] = reconstruction(interaction(np.delete(predicted, i, 0)),
                                         interaction(np.delete(actual, i, 0)))
    return dict(pairwise=pairwise, omit=drop)


def run(path: Path, cache: Path) -> dict:
    import torch

    from .regimes import configurations
    from .tda_run import gradient_matrix, load

    torch.set_num_threads(1)
    data, manifest = load(cache)
    if json.loads((path / "original/design.json").read_text()) != json.loads(json.dumps(manifest)):
        raise ValueError("design mismatch")
    g = gradient_matrix(data.weights, data.x, data.y).numpy()
    q = gradient_matrix(data.weights, data.qx, data.qy).numpy()
    actual, schedules, removed = archive(path)
    actual, schedules = actual[1:], schedules[1:]
    baselines = np.asarray([configurations(p)[i].baseline for p, i in manifest["train"]])
    lr = manifest["lr"]
    full, epochs = predict(g, q, schedules, removed, lr)
    variants = substitutions(g, schedules, baselines == baselines.max())
    controls = {}
    for name, derivative in variants.items():
        panel = np.stack([project(g, q, order, resp, lr).sum(0)[removed].sum(1)
                          for order, resp in zip(schedules, derivative, strict=True)])
        controls[name] = evaluate(panel, actual)
    omission = [evaluate(full["matched"] - epoch, actual)["interaction_recovered"]
                for epoch in epochs.transpose(1, 0, 2, 3)]
    return dict(controls=controls, matched=sensitivity(actual, full["matched"]),
                without_epoch=omission)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.path, args.cache), allow_nan=False, indent=2))
