"""Score first, then measure full and filtered training on independent orders."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from .balanced_run import write
from .ensemble import EVALUATION, METHODS, SCORING, design, selections
from .tda_run import load, replay, scores


def run(cache: Path, previous: Path, output: Path) -> None:
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=False)
    data, config = load(cache)
    plan = design(previous)
    for key in ("train", "query"):
        if plan[key] != config[key]:
            raise ValueError("unexpected inputs")
    plan.update(lr=config["lr"], torch=config["torch"])
    write(output / "design.json", plan)
    checks, matrices = {}, {}
    # Recheck the previously problematic schedule first. Store in the planned order.
    for seed in sorted(SCORING, key=lambda s: s != 6107):
        values, checks[seed] = scores(data, torch.tensor(plan["orders"][seed]))
        matrices[seed] = {k: values[k] for k in METHODS}
        print(f"Scored {seed} at {time.monotonic()-start:.1f}s", checks[seed], flush=True)
    members = {k: np.stack([matrices[s][k] for s in SCORING]) for k in METHODS}
    top = selections(members)
    np.savez_compressed(output / "scores.npz", **members)
    write(output / "checks.json", checks)
    write(output / "top.json", {k: v.tolist() for k, v in top.items()})
    artifacts = ("design.json", "scores.npz", "top.json", "checks.json")
    frozen = {k: hashlib.sha256((output/k).read_bytes()).hexdigest() for k in artifacts}
    write(output / "frozen.json", frozen)
    print("All scores and targeted removals frozen", flush=True)

    counts, rows = {}, []
    for seed in EVALUATION:
        result = replay(data, torch.tensor(plan["orders"][seed]), top,
                        removed=np.asarray(plan["removed"]))
        counts[seed] = result.pop("retrains")
        rows.append(result)
        print(f"Evaluated {seed} at {time.monotonic()-start:.1f}s", flush=True)
    np.savez_compressed(output / "outcomes.npz", seeds=EVALUATION,
                        intact=[r["intact"] for r in rows], bank=[r["bank"] for r in rows],
                        **{k: [r["targeted"][k] for r in rows] for k in top})
    write(output / "complete.json", dict(retrains=counts, elapsed=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("cache", "previous", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.cache, args.previous, args.output)
