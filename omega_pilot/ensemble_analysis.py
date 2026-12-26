"""Check the sealed experiment and compare methods under both uncertainty models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .ensemble import EVALUATION, METHODS, SCORING, SIZES, design, selections
from .ensemble_stats import conditional_bootstrap, intervals, positive, schedule_bootstrap
from .tda_design import BANK, QUERIES
from .tda_metrics import lds


def read(root: Path, previous: Path) -> tuple[dict, np.ndarray, dict, dict]:
    def load(name):
        return json.loads((root/name).read_text())

    hashes = load("frozen.json")
    for name in ("design.json", "scores.npz", "top.json", "checks.json"):
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"changed artifact {name}")
    plan = load("design.json")
    for key, expected in json.loads(json.dumps(design(previous))).items():
        if plan[key] != expected:
            raise ValueError(f"unexpected {key} in plan")
    with np.load(root / "scores.npz", allow_pickle=False) as f:
        members = {m: f[m] for m in METHODS}
    top = selections(members)
    if load("top.json") != {k: v.tolist() for k, v in top.items()}:
        raise ValueError("incorrect top choices")
    with np.load(root / "outcomes.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["seeds"], EVALUATION)
        banks = f["bank"]
        intact = f["intact"]
        targeted = {k: f[k] for k in top}
    if banks.shape != (len(EVALUATION), BANK, QUERIES) or not np.isfinite(banks).all():
        raise ValueError("invalid random bank")
    for x in (intact, *targeted.values()):
        if x.shape != (len(EVALUATION), QUERIES) or not np.isfinite(x).all():
            raise ValueError("invalid query outcomes")
    targeted["random"] = banks.mean(1)
    removed = np.array(plan["removed"])
    sums = {m: v[:, removed].sum(axis=2) for m, v in members.items()}
    unique = np.unique(np.sort(np.concatenate([removed, *top.values()]), axis=1), axis=0)
    counts = load("complete.json")["retrains"]
    if counts != {str(s): len(unique) for s in EVALUATION}:
        raise ValueError("incomplete intervention runs")
    return sums, banks, targeted, top


def curve(predictions: np.ndarray, target: np.ndarray) -> dict:
    """Use all nonoverlapping scorer blocks, without optimizing the block size."""
    results = {}
    for n in SIZES:
        blocks = np.split(predictions, len(predictions)//n)
        values = [lds(block.mean(0), target, 0)["lds"] for block in blocks]
        results[n] = dict(mean=float(np.mean(values)), blocks=values)
    return results


def score_summary(sums: dict, banks: np.ndarray, targeted: dict, top: dict) -> dict:
    target = banks.mean(0)
    curves = {m: curve(x, target) for m, x in sums.items()}
    ranks = {}
    for m, values in curves.items():
        ranks[m] = values[len(SCORING)]["mean"]
        ranks[m+"_single"] = values[1]["mean"]
        ranks[m+"_wrong"] = lds(np.roll(sums[m].mean(0), -1, 1), target, 0)["lds"]
    changes = {k: float(x.mean()) for k, x in targeted.items()}
    cond_l, cond_q = conditional_bootstrap(sums, banks, targeted)
    sched_l, sched_q = schedule_bootstrap(sums, banks, targeted)

    def contrast(key: str, other: str | None = None) -> dict:
        result = {}
        for name, estimates, cond, sched in (("lds", ranks, cond_l, sched_l),
                                             ("qld", changes, cond_q, sched_q)):
            if key not in estimates or (other and other not in estimates):
                continue
            point, a, b = estimates[key], cond[key], sched[key]
            if other:
                point, a, b = point-estimates[other], a-cond[other], b-sched[other]
            result[name] = intervals(point, a, b)
        return result

    methods = {}
    for m, other in (METHODS, METHODS[::-1]):
        comparisons = {key: contrast(m, key) for key in (other, m+"_wrong", "random", m+"_single")}
        passed = all(positive(stat) for key in (other, m+"_wrong", "random")
                     for stat in comparisons[key].values())
        halves = {}
        for suffix, values in zip(("a", "b"), np.split(sums[m], 2), strict=True):
            key = m+"_"+suffix
            halves[suffix] = dict(lds=lds(values.mean(0), target, 0)["lds"], qld=changes[key])
        methods[m] = dict(**contrast(m), wrong=contrast(m+"_wrong"),
                          single=contrast(m+"_single"), gain=positive(comparisons[m+"_single"]["lds"]),
                          comparisons=comparisons, passes=passed, scoring_halves=halves,
                          distinct_top_tuples=len(np.unique(top[m])),
                          wide_fraction=float((top[m] % 2).mean()))
    left, right = np.split(banks, 2)
    return dict(methods=methods, random=contrast("random"), curves=curves,
                evaluation_agreement=lds(left.mean(0), right.mean(0), 0)["lds"],
                individual_orders={m: [lds(sums[m].mean(0), b, 0)["lds"] for b in banks]
                                   for m in METHODS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(score_summary(*read(args.root, args.previous)), indent=2, allow_nan=False))
