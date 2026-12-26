"""Cross every frozen deletion set with each recipient on cached features."""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .astra import score_astra
from .balance import POOLS, views
from .balanced_run import write
from .benchmark import activation, score
from .specificity import EVALUATION, METHODS, SCORING, design, selections
from .tda_run import Data, load, replay, scores


def inputs(runs: Path, plan: dict) -> Data:
    data, config = load(runs / "regimes-28370")
    if config["train"] != plan["train"]:
        raise ValueError("changed training panel")
    root = runs / "balanced-28355"
    caches, records = {}, {}
    for p in POOLS:
        records[p] = json.loads((root / f"inputs-{p}.json").read_text())["views"]
        for expected, row in zip(views(p), records[p], strict=True):
            if any(row[k] != v for k, v in asdict(expected).items()):
                raise ValueError("unexpected query split")
        caches[p] = torch.load(root / f"cache-{p}.pt", weights_only=True, map_location="cpu")
        if not torch.equal(caches[p]["weights"].double(), data.weights):
            raise ValueError("different checkpoint")

    def gather(key):
        return torch.stack([caches[p][key][i] for p, i in plan["queries"]]).double()

    plan.update(lr=config["lr"], torch=config["torch"], cache_jobs=[28370, 28355],
                views=[records[p][i] for p, i in plan["queries"]])
    return replace(data, qx=gather("features"), qy=gather("target"))


def run(runs: Path, output: Path) -> None:
    start = monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir()
    plan = design()
    data = inputs(runs, plan)
    write(output / "design.json", plan)
    fixed = activation(data).numpy()
    a = data.x.flatten(0, 1)
    basis = torch.linalg.eigh(a.T @ a).eigenvectors
    checks, rows = {}, []
    for seed in SCORING:
        batches = torch.tensor(plan["orders"][seed])
        row, checks[seed] = score(data, batches, basis, seed)
        extra, checks[seed]["astra"] = score_astra(
            data, batches, basis, checks[seed]["damping"], torch.from_numpy(row["ekfac"]))
        original, checks[seed]["unroll"] = scores(data, batches)
        np.testing.assert_allclose(row["cosine"], original["cosine"], rtol=1e-10, atol=1e-12)
        row.update(extra, trajectory=original["trajectory"], activation=fixed)
        rows.append(row)
        print(f"Scored {seed} after {monotonic()-start:.1f}s")
    matrices = {k: np.stack([row[k] for row in rows]) for k in METHODS}
    means = {k: values.mean(0) for k, values in matrices.items()}
    top, unique = selections(means)
    np.savez_compressed(output / "members.npz", **matrices)
    np.savez_compressed(output / "means.npz", **means)
    write(output / "checks.json", checks)
    write(output / "top.json", {m: ids.tolist() for m, ids in top.items()})
    files = ("design.json", "checks.json", "means.npz", "top.json", "members.npz")
    write(output / "frozen.json", {f: hashlib.sha256((output/f).read_bytes()).hexdigest()
                                   for f in files})
    print(f"Frozen {len(unique)} distinct triples")
    changes, intact = [], []
    for seed in EVALUATION:
        result = replay(data, torch.tensor(plan["orders"][seed]), {}, removed=unique)
        if result["retrains"] != len(unique):
            raise ValueError("wrong number of interventions")
        changes.append(result["bank"])
        intact.append(result["intact"])
        print(f"Evaluated {seed} after {monotonic()-start:.1f}s")
    np.savez_compressed(output / "cross.npz", seeds=EVALUATION, removed=unique,
                        changes=changes, intact=intact)
    write(output / "complete.json", dict(unique=len(unique), elapsed=monotonic()-start))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
