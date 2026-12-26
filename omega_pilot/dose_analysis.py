"""Offline summaries of local direction, parameter distance and actual updates."""

import json
import sys
from pathlib import Path

import numpy as np

from .eth3d_benchmark import REFERENCE, digest
from .selection import RANDOM_COUNT, SEEDS

FIELDS = ("synthetic", "clip", *REFERENCE, "dslr_mean")


def read(archive: Path) -> tuple[dict, dict]:
    hashes = json.loads((archive/"complete.json").read_text())["hashes"]
    for file in ("design.json", "curves.npz"):
        if digest(archive/file) != hashes[file]:
            raise ValueError(f"unexpected file change {file}")
    spec = json.loads((archive/"design.json").read_text())
    if tuple(spec["columns"]) != FIELDS[:-1] or tuple(spec["seeds"]) != SEEDS:
        raise ValueError("unexpected development panel")
    previous = archive.parent/"eth3d-28417"
    if spec["source"]["policies"] != digest(previous/"policies.json"):
        raise ValueError("unknown policies")
    plan = json.loads((previous/"policies.json").read_text())
    if spec["policies"] != list(plan["choices"]):
        raise ValueError("policy order changed")
    with np.load(archive/"curves.npz") as panels:
        data = dict(panels)
    if not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("non-finite diagnostic")
    zero = data["line"][:, spec["alphas"].index(0.)]
    np.testing.assert_allclose(zero, np.broadcast_to(data["initial"], zero.shape), atol=1e-10)
    np.testing.assert_allclose(data["steps_0"][:, -1], data["line"][:, -1], atol=1e-10)
    np.testing.assert_allclose(data["norm_0"][:, -1], data["norm"], atol=1e-12)
    np.testing.assert_allclose(data["slope_1"], spec["rates"][1]*data["slope_0"], atol=1e-10)
    return spec, data


def columns(x: np.ndarray) -> dict:
    return dict(zip(FIELDS, np.asarray(x).tolist(), strict=True))


def include_mean(x: np.ndarray) -> np.ndarray:
    return np.concatenate([x, x[..., 2:].mean(-1, keepdims=True)], axis=-1)


def describe(deltas: np.ndarray) -> dict:
    """Count directions once per actual input row, retaining scene variation."""
    values = include_mean(deltas.reshape(-1, 5))
    return dict(n=len(values), mean=columns(values.mean(0)), smaller=columns((values < 0).sum(0)),
                larger=columns((values > 0).sum(0)),
                joint=int(((values[:, 0]<0) & (values[:, 2:5]<0).all(1)).sum()))


def summarize(archive: Path) -> dict:
    spec, data = read(archive)
    mask = np.array([m.startswith("random_") for m in spec["policies"]])
    if mask.sum() != RANDOM_COUNT:
        raise ValueError("expected balanced random controls")
    base = data["initial"]
    output = dict(initial=columns(include_mean(base)))
    for key, idx in (("random", mask), ("all", np.ones_like(mask))):
        row = dict(line={}, matched={}, null={}, paths={})
        for field, xs in (("line", spec["alphas"]), ("matched", (.01, 1.)), ("null", (.01, 1.))):
            for i, value in enumerate(xs):
                row[field][str(value)] = describe(data[field][:, i][:, idx] - base)
        for r, rate in enumerate(spec["rates"]):
            path = {}
            for j, step in enumerate(spec["steps"]):
                current = describe(data[f"steps_{r}"][:, j][:, idx] - base)
                current["mean_norm"] = float(data[f"norm_{r}"][:, j][:, idx].mean())
                path[str(step)] = current
            row["paths"][str(rate)] = path
        row["final_derivative"] = describe(data["slopes"][:, idx])
        row["first_derivative"] = describe(data["slope_0"][:, idx])
        row["descent_derivative"] = describe(data["full_slope"][idx])
        output[key] = row
    output["policies"] = {}
    for i, name in enumerate(spec["policies"]):
        if mask[i]:
            continue
        points = dict(final=data["line"][:, -1, i], small_rate=data["steps_1"][:, -1, i],
                      matched=data["matched"][:, 1, i], small_matched=data["matched"][:, 0, i])
        output["policies"][name] = {k: columns(include_mean(x-base).mean(0)) for k, x in points.items()}
    return output


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
