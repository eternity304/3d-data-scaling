"""Exploratory batch-size × first-step scaling check, with no optimizer fitting."""

import sys
from pathlib import Path

import numpy as np
import torch

from .balanced_run import write
from .dose import directional, gradients, lengths, match, measure
from .dose_run import load, panels_for
from .eth3d_benchmark import digest
from .run import RATES
from .selection import SEEDS, batches
from .specificity import design
from .specificity_run import inputs
from .tda_run import gradient_matrix

FRACTIONS = (.01, 1.)


def direction(g: torch.Tensor, adaptive: bool) -> torch.Tensor:
    """Bias-corrected first AdamW step with zero initial moments and zero decay."""
    return -RATES["adamw"] * g / (g.abs() + 1e-8) if adaptive else -g


def run(root: Path, replay: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir()
    spec = load(replay/"design.json")
    hashes = load(replay/"complete.json")["hashes"]
    for name in ("design.json", "curves.npz"):
        if digest(replay/name) != hashes[name]:
            raise ValueError("changed source")
    path = Path("research/eth3d-28417/policies.json")
    if digest(path) != spec["source"]["policies"]:
        raise ValueError("policy file mismatch")
    plan = load(path)
    with np.load(replay/"curves.npz") as original:
        norm = original["norm_0"][:, 0]
        slope = original["slope_0"]
        first = original["steps_0"][:, 0]
        baseline = original["initial"]
    radius = torch.tensor(np.median(norm), dtype=torch.double)
    data = inputs(root/"runs", design())
    panels = panels_for(root, data, spec["source"])
    w = data.weights
    grads = gradients(panels, w)
    examples = gradient_matrix(w, data.x, data.y).reshape(len(data.x), *w.shape)
    selected = np.array(list(plan["choices"].values()))
    arrays = dict(initial=baseline)
    for kind in ("mini", "full"):
        groups = [selected[:, batches(s)[0]] for s in SEEDS] if kind == "mini" else [selected]
        for adaptive in (False, True):
            key = kind + ("_adam" if adaptive else "_raw")
            slopes, values = [], []
            for i, ids in enumerate(groups):
                d = direction(examples[ids].mean(1), adaptive)
                if key == "mini_adam":
                    np.testing.assert_allclose(lengths(d).numpy(), norm[i], atol=1e-12, rtol=1e-9)
                    np.testing.assert_allclose(directional(grads, d).numpy(), slope[i], atol=1e-9)
                    np.testing.assert_allclose(measure(panels, w+d).numpy(), first[i], atol=1e-9)
                step = match(d, radius)
                slopes.append(directional(grads, step))
                values.append(torch.stack([measure(panels, w+f*step) for f in FRACTIONS]))
            arrays[key] = torch.stack(values).numpy()
            arrays[key+"_slope"] = torch.stack(slopes).numpy()
    np.savez_compressed(output/"directions.npz", **arrays)
    write(output/"audit.json", dict(radius=float(radius), fractions=FRACTIONS, source=hashes,
          policies=spec["policies"], seeds=SEEDS, columns=spec["columns"],
          digest=digest(output/"directions.npz")))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
