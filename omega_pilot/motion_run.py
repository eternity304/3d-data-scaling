"""Audit paired motion inputs, freeze predictions, then replay four-step interventions."""

import argparse
import json
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch

from .balance import ORDERS, arm_indices
from .balanced_analysis import decision
from .balanced_run import write
from .eth3d import SHA256, WINDOWS
from .motion import CHANGED, PATHS, relation, views
from .regime_run import angle_gradient, partition, predicted_decrease, write_rows
from .regimes import EVALUATE, STUDIES, TRAIN
from .rotation import intervene, readout

GROUPS = ("matched", "opposite", "orthogonal", "mismatched")
DOMAINS = ("synthetic", "real")


def audit(pool: int, old: list[dict], new: list[dict]) -> None:
    """Require identical scene identity, focal length and rendered anchor per row."""
    for view, original, changed in zip(views(pool), old, new, strict=True):
        if any(original[k] != v for k, v in asdict(view).items()):
            raise ValueError("bad original split")
        if any(original[k] != changed[k] for k in (*asdict(view), "anchor", "focal")):
            raise ValueError("unpaired scene")
        if tuple(changed["direction"]) != PATHS[pool].direction:
            raise ValueError("bad motion")
        if changed["rgb"] == original["rgb"]:
            raise ValueError("unchanged support images")


def load_inputs(original: Path, changed: Path, dtype: torch.dtype) -> tuple[dict, dict]:
    def manifest(folder, key):
        return json.loads((folder / f"inputs-{key}.json").read_text())["views"]

    def load(folder, key, n):
        data = torch.load(folder / f"cache-{key}.pt", map_location="cpu", weights_only=True)
        if len(data["features"]) != n or len(data["target"]) != n:
            raise ValueError("wrong cache length")
        return {k: x.to(dtype) for k, x in data.items()}

    real = load(changed, "real", len(WINDOWS))
    for window, meta in zip(WINDOWS, manifest(changed, "real"), strict=True):
        if tuple(meta["indices"]) != window or meta["archive_sha256"] != SHA256:
            raise ValueError("bad real window")
    fixed, varied = {}, {}
    for pool in STUDIES:
        fixed[pool] = partition(load(original, pool, 64), True)
        if pool in CHANGED:
            old = [r for r in manifest(original, pool) if r["role"] != "score"]
            audit(pool, old, manifest(changed, pool))
            varied[pool] = load(changed, pool, TRAIN + EVALUATE)
        else:
            varied[pool] = fixed[pool]
        for data in (fixed[pool], varied[pool]):
            if not torch.equal(data["weights"], real["weights"]):
                raise ValueError("checkpoint mismatch")
    return {"fixed": fixed, "varied": varied}, real


def groups(values: dict[str, list[float]]) -> dict[str, float]:
    values = dict(values, mismatched=values["opposite"] + values["orthogonal"])
    return {key: mean(items) for key, items in values.items()}


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def geometry(gradients: dict) -> dict:
    result = {}
    for label, g in gradients.items():
        values = {key: [] for key in GROUPS[:-1]}
        for i, j in combinations(STUDIES, 2):
            values[relation(i, j)].append(cosine(g[i], g[j]))
        result[label] = groups(values)
    result["redirect"] = {p: cosine(gradients["fixed"][p], gradients["varied"][p])
                          for p in CHANGED}
    result["contrast"] = contrast(result, "matched", "mismatched")
    return result


def contrast(results: dict, a: str, b: str) -> float:
    return ((results["varied"][a] - results["varied"][b])
            - (results["fixed"][a] - results["fixed"][b]))


def metrics(pool: int, scores: dict, errors: list[float]) -> dict:
    regrets, hits = ({k: [] for k in ("own", *GROUPS[:-1])} for _ in range(2))
    for source, score in scores.items():
        cost, accuracy, _ = decision(score, errors)
        regrets[relation(pool, source)].append(cost)
        hits[relation(pool, source)].append(accuracy)
    random, _, _ = decision([0.] * len(errors), errors)
    return dict(regret=dict(groups(regrets), random=random), hit=groups(hits))


def average(rows: list[dict]) -> dict:
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def summarize(rows: list[dict]) -> dict:
    result = {}
    for domain in DOMAINS:
        summary = {}
        by_pool = {}
        for label in ("fixed", "varied"):
            matched = [r for r in rows if r["condition"] == label]
            by_pool[label] = {p: average([r[domain]["regret"] for r in matched if r["pool"] == p])
                              for p in STUDIES}
            summary[label] = {k: average([r[domain][k] for r in matched]) for k in ("regret", "hit")}
            summary[label]["mean_change"] = mean(r[domain]["change"] for r in matched)
        effects = {p: contrast({k: v[p] for k, v in by_pool.items()}, "mismatched", "matched")
                   for p in STUDIES}
        result[domain] = dict(**summary, pools=by_pool, effects=effects, contrast=mean(effects.values()))
    return result


def train_only(data: dict) -> dict:
    return dict(weights=data["weights"], features=data["features"][:TRAIN],
                target=data["target"][:TRAIN])


def replay(original: Path, changed: Path, output: Path, dtype: torch.dtype) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=False)
    conditions, real = load_inputs(original, changed, dtype)
    gradients, plans = {}, []
    for label, pools in conditions.items():
        train = {p: train_only(data) for p, data in pools.items()}
        g = {p: angle_gradient(data, list(range(TRAIN))) for p, data in train.items()}
        gradients[label] = g
        for pool in STUDIES:
            for order in ORDERS:
                arms = torch.tensor(arm_indices(pool)).reshape(-1, 4, 4)[:, order]
                delta = predicted_decrease(train[pool], arms)
                scores = {s: (delta * grad).sum((1, 2)).tolist() for s, grad in g.items()}
                plans.append(dict(condition=label, pool=pool, order=order,
                                  arms=arms.tolist(), scores=scores))
    write_rows(output / "predictions.jsonl", plans)
    rows = []
    for plan in plans:
        label, pool = plan["condition"], plan["pool"]
        data = dict(conditions[label][pool])
        for key in ("features", "target"):
            data[key] = torch.cat([data[key], real[key]])
        _, frozen = readout(data["weights"][None], data["features"][None, TRAIN:],
                            data["target"][None, TRAIN:])
        outcomes = intervene(data, torch.tensor(plan["arms"]), "adamw")["4"]
        row = dict(condition=label, pool=pool, order=plan["order"])
        for domain, part in zip(DOMAINS, (slice(None, EVALUATE), slice(EVALUATE, None)), strict=True):
            errors = [mean(arm[part]) for arm in outcomes]
            before = mean(frozen[0, part].tolist())
            row[domain] = dict(errors=errors, frozen=before, change=mean(errors)-before,
                               **metrics(pool, plan["scores"], errors))
        rows.append(row)
    write_rows(output / "outcomes.jsonl", rows)
    write(output / "summary.json", dict(geometry=geometry(gradients), **summarize(rows),
                                        real_frozen=rows[0]["real"]["frozen"], dtype=str(dtype)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("original", "changed", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--double", action="store_true")
    args = parser.parse_args()
    replay(args.original, args.changed, args.output, torch.float64 if args.double else torch.float32)
