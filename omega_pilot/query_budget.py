"""Post hoc controls for query set size, using the same saved arm outcomes."""

import json
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, arm_indices
from .balanced_analysis import decision
from .regime_run import angle_gradient, partition, predicted_decrease
from .regimes import STUDIES
from .rotation import readout


def subsets() -> dict[int, list[list[int]]]:
    """Partition 32 candidates at each size. Each subset has equal baseline counts."""
    mixed = [[2*i + (i+offset) % 2 for i in range(16)] for offset in (0, 1)]
    return {8: [row[j:j+8] for row in mixed for j in (0, 8)],
            16: mixed, 32: [list(range(32))]}


def mixed_costs(delta, data, start, errors):
    """Enumerate all 70 four-wide allocations on a fixed group of eight scenes."""
    ids = slice(start, start+16)
    w = data["weights"].repeat(16, 1, 1).requires_grad_()
    _, angle = readout(w, data["features"][ids, None], data["target"][ids, None])
    g, = torch.autograd.grad(angle.sum(), w)
    # Project per scene then average. This avoids building a gradient per assignment.
    values = delta.flatten(1) @ g.flatten(1).T
    groups = [[2*i + int(i in wide) for i in range(8)] for wide in combinations(range(8), 4)]
    scores = values[:, groups].mean(-1).T.tolist()
    return mean(mean(decision(s, y)[0] for y in errors) for s in scores)


def audit(cache: Path, archive: Path) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outcomes = [json.loads(line) for line in (archive / "outcomes.jsonl").read_text().splitlines()]
    sources = {}
    for pool in STUDIES:
        data = torch.load(cache / f"cache-{pool}.pt", map_location="cpu", weights_only=True)
        sources[pool] = partition(data, False)
    rows, balanced = [], []
    for idx, pool in enumerate(STUDIES):
        other = STUDIES[(idx + 1) % len(STUDIES)]
        for order in ORDERS:
            record, = [r for r in outcomes if r["pool"] == pool and tuple(r["order"]) == order]
            errors = [[mean(row[b::2]) for row in record["angles"]] for b in (0, 1)]
            indices = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            delta = predicted_decrease(sources[pool], indices)
            balanced.append(dict(
                pool=pool, order=order,
                own=mean(mixed_costs(delta, sources[pool], i, errors) for i in (0, 16)),
                transfer=mean(mixed_costs(delta, sources[other], i, errors) for i in (0, 16)),
                scoring=mixed_costs(delta, sources[pool], 32, errors),
            ))
            for source in (pool, other):
                for size, groups in subsets().items():
                    costs = []
                    for ids in groups:
                        query = angle_gradient(sources[source], ids)
                        scores = (delta * query).sum((1, 2)).tolist()
                        costs.append(mean(decision(scores, y)[0] for y in errors))
                    # Average decision costs, not gradients, across disjoint subsets.
                    rows.append(dict(pool=pool, order=order, source=source, size=size,
                                     costs=costs, regret=mean(costs)))
    summary = {}
    for size in subsets():
        for label in ("own", "transfer"):
            by_pool = [mean(r["regret"] for r in rows if r["size"] == size and r["pool"] == p
                            and (r["source"] == p) == (label == "own")) for p in STUDIES]
            summary[f"{label}_{size}"] = dict(mean=mean(by_pool), pools=by_pool)
    for key in ("own", "transfer", "scoring"):
        values = [mean(r[key] for r in balanced if r["pool"] == p) for p in STUDIES]
        summary[key + "_all_mixes"] = dict(mean=mean(values), pools=values)
    return dict(summary=summary, records=rows, all_mixes=balanced)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), allow_nan=False, indent=2))
