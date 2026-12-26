"""Score on the fixed Stage 2 panel and replay only targeted interventions."""

import argparse
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .astra import score_astra
from .balanced_run import write
from .benchmark import activation, score, timed
from .ensemble import EVALUATION, SCORING, design
from .tda_design import K, proponents
from .tda_run import load, replay


def run(cache: Path, previous: Path, output: Path, astra_from: Path | None = None) -> None:
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=False)
    data, config = load(cache)
    plan = design(previous)
    plan.update(lr=config["lr"], torch=config["torch"])
    archive = previous.parent / "ensemble-28398"
    if json.loads(json.dumps(plan)) != json.loads((archive / "design.json").read_text()):
        raise ValueError("panel or configuration mismatch")
    if any(plan[k] != config[k] for k in ("train", "query")):
        raise ValueError("cache split mismatch")
    once = {}
    if astra_from is None:
        with timed(once, "activation"):
            fixed = activation(data).numpy()
    else:
        hashes = json.loads((astra_from / "frozen.json").read_text())
        for name in ("checks.json", "scores.npz"):
            if hashlib.sha256((astra_from/name).read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"changed reference {name}")
        prior = json.loads((astra_from / "checks.json").read_text())["scoring"]
        with np.load(astra_from / "scores.npz") as baseline:
            ekfac = torch.from_numpy(baseline["ekfac"])
    with timed(once, "input_basis"):
        a = data.x.flatten(0, 1)
        basis = torch.linalg.eigh(a.T @ a).eigenvectors
    with np.load(archive / "scores.npz") as baseline:
        cosine = baseline["cosine"]
    checks, rows = {}, []
    for i, seed in enumerate(SCORING):
        batches = torch.tensor(plan["orders"][seed])
        if astra_from is None:
            row, checks[seed] = score(data, batches, basis, seed)
            np.testing.assert_allclose(row.pop("cosine"), cosine[i], rtol=1e-10, atol=1e-12)
        else:
            damping = prior[str(seed)]["damping"]
            row, checks[seed] = score_astra(data, batches, basis, damping, ekfac[i])
        rows.append(row)
        print(f"Scored {seed} at {perf_counter()-start:.1f}s", flush=True)
    members = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    if astra_from is None:
        members["activation"] = np.broadcast_to(fixed, cosine.shape)
    halves = {k: np.stack([half.mean(0) for half in np.split(v, 2)])
              for k, v in members.items()}
    means = {k: v.mean(0) for k, v in members.items()}
    top = {k: proponents(v) for k, v in means.items()}
    np.savez_compressed(output / "scores.npz", **members)
    np.savez_compressed(output / "means.npz", **means)
    np.savez_compressed(output / "halves.npz", **halves)
    np.savez_compressed(output / "sums.npz",
                        **{k: v[:, plan["removed"]].sum(2) for k, v in members.items()})
    write(output / "top.json", {k: v.tolist() for k, v in top.items()})
    write(output / "checks.json", dict(once=once, scoring=checks))
    artifacts = ("scores.npz", "means.npz", "halves.npz", "sums.npz", "top.json", "checks.json")
    frozen = {k: hashlib.sha256((output/k).read_bytes()).hexdigest() for k in artifacts}
    frozen["design.json"] = hashlib.sha256((archive / "design.json").read_bytes()).hexdigest()
    write(output / "frozen.json", frozen)
    print("Froze all scores and targeted removals", flush=True)

    counts, outcomes = {}, []
    with np.load(archive / "outcomes.npz") as bank:
        np.testing.assert_array_equal(bank["seeds"], EVALUATION)
        intact = bank["intact"]
    for i, seed in enumerate(EVALUATION):
        result = replay(data, torch.tensor(plan["orders"][seed]), top,
                        removed=np.empty((0, K), dtype=np.int64))
        np.testing.assert_allclose(result["intact"], intact[i], atol=1e-12, rtol=0)
        counts[seed] = result["retrains"]
        outcomes.append(result["targeted"])
        print(f"Evaluated {seed} at {perf_counter()-start:.1f}s", flush=True)
    np.savez_compressed(output / "outcomes.npz", seeds=EVALUATION,
                        **{k: [row[k] for row in outcomes] for k in top})
    write(output / "complete.json", dict(retrains=counts, elapsed=perf_counter()-start,
                                        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache", "previous", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--astra-from", type=Path)
    args = parser.parse_args()
    run(args.cache, args.previous, args.output, args.astra_from)
