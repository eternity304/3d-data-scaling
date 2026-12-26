"""Exploratory test of replacing the local target gradient by an external one."""

import json
import sys
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, arm_indices
from .balanced_analysis import decision
from .regime_run import angle_gradient, partition, predicted_decrease
from .regimes import STUDIES, TRAIN


def compare(cache: Path, archive: Path) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    outcomes = [json.loads(line) for line in (archive / "outcomes.jsonl").read_text().splitlines()]
    data, targets = {}, {}
    for pool in STUDIES:
        raw = torch.load(cache / f"cache-{pool}.pt", map_location="cpu", weights_only=True)
        data[pool] = partition(raw, False)
        targets[pool] = angle_gradient(data[pool], list(range(TRAIN))).flatten()
    unit = torch.nn.functional.normalize(torch.stack(list(targets.values())), dim=1)
    similarity = (unit @ unit.T)[torch.triu_indices(len(unit), len(unit), 1).unbind()]
    rows = []
    for pool in STUDIES:
        costs = {p: [] for p in STUDIES}
        for order in ORDERS:
            row, = [r for r in outcomes if r["pool"] == pool and tuple(r["order"]) == order]
            errors = [[mean(y[b::2]) for y in row["angles"]] for b in (0, 1)]
            indices = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            delta = predicted_decrease(data[pool], indices).flatten(1)
            for source, target in targets.items():
                scores = (delta * target).sum(1).tolist()
                costs[source].extend(decision(scores, y)[0] for y in errors)
        matrix_row = [mean(costs[p]) for p in STUDIES]
        rows.append(dict(pool=pool, costs=matrix_row, own=mean(costs[pool]),
                         external=mean(mean(v) for p, v in costs.items() if p != pool)))
    return dict(rows=rows, own=mean(r["own"] for r in rows), external=mean(r["external"] for r in rows),
                cosine_mean=similarity.mean().item(), cosine_min=similarity.min().item(),
                cosine_max=similarity.max().item())


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False))
