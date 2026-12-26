"""Post hoc AdamW checks. Uses only the four private CPU feature caches."""

import json
import sys
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, POOLS, arm_indices
from .balanced_analysis import decision
from .rotation import forecast, gradients, intervene


def development(angles: list[list[float]]) -> list[float]:
    return [mean(row[4:]) for row in angles]


def audit(root: Path) -> dict:
    """Cross every scoring pool with every train pool, keeping development hidden."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = [torch.load(root / f"cache-{p}.pt", map_location="cpu", weights_only=True)
            for p in POOLS]
    queries = [gradients(pool)[1] for pool in data]
    original = json.loads((root / "outcomes.json").read_text())
    records = []
    for p, pool in enumerate(data):
        order_predictions, actual, higher_precision = [], [], []
        double = {name: tensor.double() for name, tensor in pool.items()}
        for idx, order in enumerate(ORDERS):
            indices = torch.tensor(arm_indices(p)).reshape(-1, 4, 4)[:, order]
            order_predictions.append([
                forecast(pool, indices, "adamw", q)["4"]["other_query"] for q in queries
            ])
            observed = intervene(pool, indices, "adamw")["4"]
            reference = original[2 * (len(ORDERS)*p + idx)]["4"]
            torch.testing.assert_close(torch.tensor(observed), torch.tensor(reference))
            actual.append(development(observed))
            high = forecast(double, indices, "adamw", queries[p].double())["4"]["matched"]
            high_actual = development(intervene(double, indices, "adamw")["4"])
            higher_precision.append(decision(high, high_actual)[0])

        def cost(choices):
            return mean(decision(pred, obs)[0] for pred, obs in zip(choices, actual, strict=True))

        matched = [row[p] for row in order_predictions]
        avg = [mean(values) for values in zip(*matched, strict=True)]
        cross = [cost([row[q] for row in order_predictions]) for q in POOLS]
        records.append(dict(
            pool=p, cross_query=cross, own=cross[p],
            others=mean(cross[q] for q in POOLS if q != p),
            wrong_order=cost(matched[::-1]), fixed_choice=cost([avg, avg]),
            float64=mean(higher_precision),
        ))
    fields = ("own", "others", "wrong_order", "fixed_choice", "float64")
    return dict(records=records, means={k: mean(r[k] for r in records) for k in fields})


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
