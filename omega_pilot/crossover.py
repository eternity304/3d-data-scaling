"""Cross-fit paired query baselines using cached scenes from a different pool."""

import json
import sys
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, POOLS, arm_indices, views
from .balanced_analysis import decision
from .rotation import forecast, intervene


def query_sets(pool: int, caches: list[dict], baseline: int, reverse: bool = False) -> dict:
    """Score on the first eight scenes of the next pool and evaluate on its last eight."""
    other = (pool + 1) % len(caches)
    if other == pool or baseline not in (0, 1):
        raise ValueError("need a separate pool and a narrow or wide query")
    train, held = caches[pool], caches[other]
    torch.testing.assert_close(train["weights"], held["weights"], rtol=0, atol=0)
    selected = torch.arange(baseline, 32, 2)
    if reverse:
        selected = selected.roll(8)
    ids = [views(other)[i].seed for i in selected.tolist()]
    if len(set(ids)) != 16 or set(ids).intersection(v.seed for v in views(pool)):
        raise ValueError("overlapping training, scoring or evaluation scenes")
    data = train.copy()
    for key in ("features", "target"):
        # The scoring helper expects four scoring scenes. Use all eight manually below.
        data[key] = torch.cat((train[key][:32], held[key][selected]))
    return data


def query_gradient(data):
    from .rotation import readout

    w = data["weights"][None].requires_grad_()
    _, errors = readout(w, data["features"][None, 32:40], data["target"][None, 32:40])
    return torch.autograd.grad(errors.mean(), w)[0][0]


def audit(root: Path, reverse: bool = False) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    caches = [torch.load(root / f"cache-{p}.pt", map_location="cpu", weights_only=True)
              for p in POOLS]
    rows = []
    for pool in POOLS:
        sets = [query_sets(pool, caches, b, reverse) for b in range(2)]
        gradients = [query_gradient(data) for data in sets]
        for order in ORDERS:
            indices = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            scores = [forecast(caches[pool], indices, "adamw", q)["4"]["other_query"]
                      for q in gradients]
            for b, data in enumerate(sets):
                # Only first 32 feature rows can enter optimization. Read off the
                # second eight query scenes, never used for scoring.
                angles = intervene(data, indices, "adamw")["4"]
                y = [mean(a[8:]) for a in angles]
                same, hit, gap = decision(scores[b], y)
                opposite, other_hit, _ = decision(scores[1-b], y)
                rows.append(dict(pool=pool, query_pool=(pool+1) % len(POOLS), order=order,
                                 baseline=b, same=same, opposite=opposite, gap=gap,
                                 same_hit=hit, opposite_hit=other_hit))
    result = {}
    for b, label in enumerate(("narrow", "wide")):
        group = [r for r in rows if r["baseline"] == b]
        result[label] = {k: mean(r[k] for r in group)
                         for k in ("same", "opposite", "same_hit", "opposite_hit", "gap")}
        result[label]["benefit_by_pool"] = [
            mean(r["opposite"]-r["same"] for r in group if r["pool"] == p) for p in POOLS
        ]
    return dict(summary=result, records=rows)


if __name__ == "__main__":
    result = {k: audit(Path(sys.argv[1]), reverse) for k, reverse in (("primary_split", False), ("swapped", True))}
    print(json.dumps(result, indent=2, allow_nan=False))
