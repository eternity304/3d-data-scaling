"""Exploratory cross-over check for scoring camera baseline versus evaluation baseline."""

import json
import sys
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, POOLS, arm_indices
from .balanced_analysis import decision
from .rotation import forecast, readout


def audit(root: Path) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actual = json.loads((root / "outcomes.json").read_text())
    records = []
    for pool in POOLS:
        data = torch.load(root / f"cache-{pool}.pt", map_location="cpu", weights_only=True)
        # Scoring and development both alternate narrow, wide, narrow, wide.
        w = data["weights"].unsqueeze(0).requires_grad_()
        _, angle = readout(w, data["features"][None, 32:36], data["target"][None, 32:36])
        queries = [torch.autograd.grad(angle[0, j::2].mean(), w, retain_graph=True)[0][0]
                   for j in (0, 1)]
        for o, order in enumerate(ORDERS):
            indices = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
            predictions = [forecast(data, indices, "adamw", q)["4"] for q in queries]
            measured = actual[2 * (2 * pool + o)]["4"]
            for j, label in enumerate(("narrow", "wide")):
                y = [mean(row[4+j::2]) for row in measured]
                choices = {"same": predictions[j]["other_query"],
                           "opposite": predictions[1-j]["other_query"],
                           "mixed": predictions[0]["matched"]}
                regret = {k: decision(v, y)[0] for k, v in choices.items()}
                records.append(dict(pool=pool, order=o, development=label, **regret))
    summary = {}
    for label in ("narrow", "wide"):
        subset = [row for row in records if row["development"] == label]
        summary[label] = {k: mean(row[k] for row in subset) for k in choices}
        summary[label]["same_minus_opposite_by_pool"] = [
            mean(row["same"] - row["opposite"] for row in subset if row["pool"] == pool)
            for pool in POOLS
        ]
    return dict(summary=summary, records=records)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
