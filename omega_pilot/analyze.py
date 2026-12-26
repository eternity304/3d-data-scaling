"""Aggregate complementary assignments. Replicate orders are nested within pairs."""

import json
import random
import sys
from pathlib import Path
from statistics import correlation, mean

from . import design


def sign(value: float, tolerance: float = 0) -> int:
    return int(value > tolerance) - int(value < -tolerance)


def spearman(x: list[float], y: list[float]) -> float | None:
    """Average ranks for ties on the small set of paired contrasts."""
    def ranks(values):
        ordered = sorted(values)
        return [ordered.index(v) + (ordered.count(v) - 1) / 2 for v in values]

    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return correlation(ranks(x), ranks(y))


def outcomes(predictions: list[float], actual: list[float], tolerance: float) -> dict:
    agreement = [sign(p) * sign(y, tolerance) for p, y in zip(predictions, actual, strict=True)]
    return {"hits": agreement.count(1), "misses": agreement.count(-1), "ties": agreement.count(0)}


def contrast(values: list[float], bits: list[int]) -> float:
    """Arm 1 minus arm 0 for the sum of assigned scores."""
    if len(values) != 2 * len(bits):
        raise ValueError("unmatched scene count")
    return sum((1 - 2*b) * (values[2*i+1] - values[2*i]) for i, b in enumerate(bits))


def read(root: Path, name: str):
    return json.loads((root / (name + ".json")).read_text())


def summarize(root: Path) -> dict:
    stats = read(root, "complete")
    arms, pre, manifest = (read(root, name) for name in ("arms", "pre", "manifest"))
    settings = read(root, "settings")
    plan = design.PLANS[settings.get("plan", "initial")]
    if not stats["restored"] or len(arms) != stats["arms"] or len(arms) != 24:
        raise ValueError("incomplete pilot")
    if any(read(root, "repeat").values()):
        raise ValueError("duplicate arm mismatch")
    expected = [(seed, p, arm) for seed, count in zip(plan.orders, (8, 4), strict=True)
                for p in range(count) for arm in range(2)]
    if [(a["seed"], a["pair"], a["arm"]) for a in arms] != expected:
        raise ValueError("unexpected training order or assignment")
    if any(len(a["post"]) != 8 or len(a["losses"]) != 4 for a in arms):
        raise ValueError("missing query or incomplete updates")
    n = len(plan.train) * 2
    if [m["seed"] for m in manifest] != (
        [s for s in plan.train for _ in (0, 1)] + list(plan.score + plan.dev)
    ):
        raise ValueError("unrecognized manifest")
    results = {"job": settings["job"], "stats": stats, "plan": settings.get("plan", "initial"),
               "optimizer": settings.get("optimizer", "adamw"), "lr": settings["lr"]}
    controls = {k: [m[k] for m in manifest[:n]] for k in ("visibility", "baseline")}
    controls.update({k: [m[k] for m in pre["scores"]] for k in ("loss", "norm")})
    results["visibility"] = [mean(controls["visibility"][i::2]) for i in (0, 1)]
    masks = pre["masks"]
    if masks != list(map(list, design.assignments(plan))):
        raise ValueError("mask does not match locked design")
    rng = random.Random(711)
    flips = [rng.randrange(2) for _ in plan.train]
    for metric, eps in (("rotation_deg", 1e-6), ("depth_absrel", 1e-8)):
        dots = [m["dot_" + metric] for m in pre["scores"]]
        scores = {**controls, "dot": dots,
                  "cos": [m["cos_" + metric] for m in pre["scores"]],
                  "shuffle": [dots[i ^ flips[i//2]] for i in range(n)]}
        predictions = {k: [contrast(v, bits) for bits in masks] for k, v in scores.items()}
        train = [r[metric] for r in pre["original"][:n]]
        results[metric] = {
            "narrow_wide": [mean(train[i::2]) for i in (0, 1)],
            "wide_better": sum(y < x for x, y in zip(train[::2], train[1::2], strict=True)),
            "predicted_contrasts": predictions,
        }
        for split, start in (("score", 0), ("dev", len(plan.score))):
            def average(data):
                return mean(r[metric] for r in data[start:start+4])

            original = average(pre["original"][n:])
            by_pair = [[] for _ in masks]
            for a, b in zip(arms[::2], arms[1::2], strict=True):
                p = a["pair"]
                if not (a["arm"] == 0 and b["arm"] == 1 and p == b["pair"]
                        and a["order"] == b["order"] and a["seed"] == b["seed"]
                        and masks[p] == a["bits"] and list(design.complement(a["bits"])) == b["bits"]):
                    raise ValueError("mispaired assignment")
                by_pair[p].append(average(a["post"]) - average(b["post"]))
            observed = list(map(mean, by_pair))
            results[metric][split] = {
                "original": original,
                "mean_post_equal_pairs": mean(
                    mean(average(r["post"]) for r in arms if r["pair"] == p)
                    for p in range(len(masks))
                ),
                "arms_improved": sum(average(r["post"]) < original - eps for r in arms),
                "observed_by_order": by_pair,
                "observed": observed,
                "repeat": outcomes([sign(x[0], eps) for x in by_pair if len(x) == 2],
                                   [x[1] for x in by_pair if len(x) == 2], eps),
                "rho": {k: spearman(pred, observed) for k, pred in predictions.items()},
                "agreement": {k: outcomes(pred, observed, eps) for k, pred in predictions.items()},
            }
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
