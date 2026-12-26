"""Joint, cache-independent analysis of the initial and repeat removal banks."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .tda_analysis import analyze_seed, summarize
from .tda_design import METHODS, REPEAT_SEEDS, order, removals
from .tda_metrics import lds


def mean_outcome(rows: list[dict]) -> dict:
    """Average deletion effects before computing any ranks."""
    return dict(bank=np.mean([r["bank"] for r in rows], axis=0),
                intact=np.mean([r["intact"] for r in rows], axis=0),
                targeted={k: np.mean([r["targeted"][k] for r in rows], axis=0) for k in METHODS})


def compact(value):
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items() if k != "per_query"}
    return value


def report(original: Path, repeat: Path) -> dict:
    first = summarize(original)
    with np.load(original / "scores.npz", allow_pickle=False) as f:
        scores = {k: f[k] for k in METHODS}
    orders = json.loads((repeat / "orders.json").read_text())
    outcomes, results = {}, {}
    for seed in REPEAT_SEEDS:
        np.testing.assert_array_equal(orders[str(seed)], order(seed))
        outcomes[seed] = json.loads((repeat / f"seed-{seed}.json").read_text())
        results[seed] = analyze_seed(scores, removals(), outcomes[seed])
    average = analyze_seed(scores, removals(), mean_outcome(list(outcomes.values())))
    passed = average["passes"] and sum(r["passes"] for r in results.values()) >= 3
    agreement = {f"{i}-{j}": lds(np.asarray(outcomes[i]["bank"]),
                                  np.asarray(outcomes[j]["bank"]), draws=0)["lds"]
                 for i, j in combinations(REPEAT_SEEDS, 2)}
    banks = [np.asarray(json.loads((original/f"seed-{i}.json").read_text())["bank"])
             for i in (42, 43)]
    return compact(dict(first=first, repeat=results, average=average, repeat_pass=passed,
                        repeat_pairwise=agreement, mean_agreement=float(np.mean(list(agreement.values()))),
                        first_agreement=lds(*banks), covered=int(len(np.unique(removals())))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("repeat", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.original, args.repeat), allow_nan=False, indent=2))
