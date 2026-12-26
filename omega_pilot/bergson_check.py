"""Check the same metrics against published EleutherAI GPT-2 WikiText artifacts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .tda_metrics import lds, qld

REVISION = "a9917de8a494bdf4ee272e4b1ac1eaab17f169bd"
SOURCE = "https://huggingface.co/datasets/EleutherAI/bergson-wikitext-gpt2-leaderboard-bank"
FILES = ("bank/validation.csv", "bank/subsets.json", "magic_seed43/validation.csv",
         "scores/gradient_dot/info.json", "scores/gradient_dot/scores.bin",
         "lds/lds_magic.json", "lds/lds_magic_seed43.json", "lds/lds_gradient_dot.json",
         "qld/qld_magic.json", "qld/qld_gradient_dot.json",
         "filters/filter_magic/filter_proponents.csv",
         "filters/filter_gradient_dot/filter_proponents.csv")


def bank(path: Path) -> tuple[np.ndarray, np.ndarray]:
    changes = np.full((100, 50), np.nan)
    sums = np.full_like(changes, np.nan)
    with path.open() as f:
        for row in csv.DictReader(f):
            i, j = int(row["subset"]), int(row["query"])
            if not (0 <= i < 100 and 0 <= j < 50 and np.isnan(changes[i, j])):
                raise ValueError("invalid or duplicate bank entry")
            changes[i, j], sums[i, j] = float(row["diff"]), float(row["score_sum"])
    return changes, sums


def verify(root: Path) -> dict:
    def read(name):
        return json.loads((root / name).read_text())

    def checked(result, key, method):
        ref = read(f"{key}/{key}_{method}.json")
        for field in (key, "ci95"):
            np.testing.assert_allclose(result[field], ref[field], rtol=0, atol=1e-10)
        decimals = 4 if key == "lds" else 5
        np.testing.assert_allclose(result["per_query"], ref["per_query"], rtol=0,
                                   atol=0.50001*10**(-decimals))
        return {k: result[k] for k in (key, "ci95")}

    diff, sums = bank(root / FILES[0])
    cross, same_scores = bank(root / FILES[2])
    np.testing.assert_allclose(sums, same_scores, atol=1e-12)
    subsets = np.asarray(read(FILES[1]))
    if subsets.shape != (100, 46) or subsets.min() < 0 or subsets.max() >= 4608:
        raise ValueError("unexpected removal bank")
    raw = np.fromfile(root / FILES[4], dtype=np.dtype(read(FILES[3])["dtype"]))
    if len(raw) != 4608 or not all(raw[f"written_{i}"].all() for i in range(50)):
        raise ValueError("incomplete score store")
    dot = np.stack([raw[f"score_{i}"] for i in range(50)], axis=1)
    # The public bank stores the opposite sign to proponent gradient scores.
    results = {"magic": checked(lds(sums, diff), "lds", "magic"),
               "magic_seed43": checked(lds(same_scores, cross), "lds", "magic_seed43"),
               "gradient_dot": checked(lds(-dot[subsets].sum(1), diff), "lds", "gradient_dot")}
    for name in ("magic", "gradient_dot"):
        with (root / f"filters/filter_{name}/filter_proponents.csv").open() as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["query"]))
        if [(int(r["query"]), int(r["n_removed"])) for r in rows] != [(i, 46) for i in range(50)]:
            raise ValueError("bad filter rows")
        changes = np.array([float(r["filtered_loss"])-float(r["baseline_loss"]) for r in rows])
        results[name]["removal"] = checked(qld(changes), "qld", name)
    return dict(source=SOURCE, revision=REVISION, results=results,
                observed_seed_agreement=lds(diff, cross)["lds"],
                sha256={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in FILES})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.root), indent=2, allow_nan=False))
