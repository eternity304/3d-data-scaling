"""Descriptive robustness checks on sealed selections. No selection or refitting."""

import argparse
import json
from pathlib import Path

import numpy as np

from .ensemble import METHODS
from .ensemble_analysis import read
from .tda_metrics import lds


def overlap(left: np.ndarray, right: np.ndarray) -> dict:
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("require aligned query by tuple tables")
    counts = [len(set(x) & set(y)) for x, y in zip(left, right, strict=True)]
    return dict(shared=sum(counts), slots=left.size,
                identical=sum(n == left.shape[1] for n in counts), queries=len(counts))


def audit(root: Path, previous: Path) -> dict:
    sums, banks, targeted, top = read(root, previous)
    results = {}
    for m in METHODS:
        a, b = np.split(sums[m], 2)
        results[m] = dict(
            top_overlap=overlap(top[m+"_a"], top[m+"_b"]),
            half_agreement=lds(a.mean(0), b.mean(0), 0)["lds"],
            positive_vs_random=int(((targeted[m]-targeted["random"]).mean(1) > 0).sum()),
            mean_individual_lds=float(np.mean([lds(sums[m].mean(0), y, 0)["lds"] for y in banks])))

    def delta(x, y):
        return lds(x["trajectory"], y, 0)["lds"] - lds(x["cosine"], y, 0)["lds"]

    fixed = {k: v.mean(0) for k, v in sums.items()}
    truth = banks.mean(0)
    omit_score = [delta({k: np.delete(v, i, 0).mean(0) for k, v in sums.items()}, truth)
                  for i in range(len(sums["trajectory"]))]
    omit_eval = [delta(fixed, np.delete(banks, i, 0).mean(0)) for i in range(len(banks))]
    return dict(methods=results, cross_method=overlap(top["trajectory"], top["cosine"]),
                omit_one_scorer=omit_score, omit_one_evaluator=omit_eval,
                trajectory_qld_wins=int(((targeted["trajectory"]-targeted["cosine"]).mean(1) > 0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.previous), indent=2, allow_nan=False))
