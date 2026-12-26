"""Exploratory rank checks within the four possible baseline-count strata."""

import argparse
import json
from pathlib import Path

import numpy as np

from .ensemble import METHODS
from .ensemble_analysis import read
from .ensemble_stats import schedule_bootstrap
from .regimes import configurations
from .tda_metrics import lds


def counts(design: dict) -> np.ndarray:
    values = np.array([configurations(p)[i].baseline for p, i in design["train"]])
    return (values == values.max())[design["removed"]].sum(axis=1)


def check(root: Path, previous: Path) -> dict:
    sums, banks, _, _ = read(root, previous)
    groups = counts(json.loads((root/"design.json").read_text()))
    target = banks.mean(0)
    wide = np.broadcast_to(groups[:, None], target.shape)
    result = dict(count_only=lds(wide, target, 0)["lds"])
    strata, pooled, draws = {}, {}, {}
    for count in range(4):
        mask = groups == count
        sub = {k: v[:, mask] for k, v in sums.items()}
        observed = banks[:, mask]
        row = dict(n=int(mask.sum()))
        # Reusing the same bootstrap seed pairs schedule draws across strata.
        samples, _ = schedule_bootstrap(sub, observed, {})
        for m in METHODS:
            pred = sub[m].mean(0)
            for key, value in ((m, pred), (m+"_wrong", np.roll(pred, -1, axis=1))):
                rho = lds(value, observed.mean(0), 0)["lds"]
                row[key] = rho
                pooled[key] = pooled.get(key, 0.) + mask.mean()*rho
                draws[key] = draws.get(key, 0.) + mask.mean()*samples[key]
        strata[count] = row
    contrasts = {}
    for x, y in (METHODS, ("trajectory", "trajectory_wrong"), ("cosine", "cosine_wrong")):
        contrasts[f"{x}_minus_{y}"] = dict(estimate=pooled[x]-pooled[y],
            schedule_interval=np.quantile(draws[x]-draws[y], [.025, .975]).tolist())
    return dict(**result, by_count=strata, weighted=pooled, contrasts=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.previous), allow_nan=False, indent=2))
