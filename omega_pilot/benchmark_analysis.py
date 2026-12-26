"""Reconstruct the multi-method comparison without model weights or training."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from .ensemble import EVALUATION, METHODS, SCORING
from .ensemble_analysis import read
from .ensemble_stats import intervals, schedule_bootstrap, weights
from .tda_design import QUERIES, proponents
from .tda_metrics import BOOTSTRAPS, lds

BASE = "ensemble-28398"
JOBS = ("benchmark-28401", "benchmark-28403")


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive(source: Path, dest: Path, design: Path) -> None:
    """Validate scratch scoring artifacts and retain compact bootstrap inputs."""
    root = source / "replay"
    removed = np.array(load(design)["removed"])
    hashes = load(root / "frozen.json")
    for name, expected in hashes.items():
        if digest(design if name == "design.json" else root / name) != expected:
            raise ValueError(f"unsealed {name}")
    panels = {}
    with (np.load(root / "scores.npz") as raw, np.load(root / "means.npz") as means,
          np.load(root / "halves.npz") as halves, np.load(root / "sums.npz") as sums):
        for key, matrix in raw.items():
            np.testing.assert_array_equal(matrix.mean(0), means[key])
            np.testing.assert_array_equal([x.mean(0) for x in np.split(matrix, 2)], halves[key])
            panels[key] = matrix[:, removed].sum(2)
            if key in sums:
                np.testing.assert_array_equal(panels[key], sums[key])
    dest.mkdir()
    for name in ("modules.txt", "revision.txt", "packages.txt"):
        shutil.copyfile(source / name, dest / name)
    for name in ("means.npz", "halves.npz", "checks.json", "top.json", "frozen.json",
                 "complete.json", "outcomes.npz"):
        shutil.copyfile(root / name, dest / name)
    np.savez_compressed(dest / "panels.npz", **panels)
    manifest = {p.name: digest(p) for p in dest.iterdir()}
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def collect(root: Path) -> tuple[dict, np.ndarray, dict, dict, dict]:
    base = root / BASE
    design = base / "design.json"
    removed = np.array(load(design)["removed"])
    sums, bank, outcomes, _ = read(base, root / "tda")
    targets = {k: outcomes[k] for k in METHODS}
    targets["random"] = outcomes["random"]
    with np.load(base / "scores.npz") as scores:
        means = {m: scores[m].mean(0) for m in METHODS}
        halves = {m: [x.mean(0) for x in np.split(scores[m], 2)] for m in METHODS}
    for name in JOBS:
        path = root / name
        for file, expected in load(path / "manifest.json").items():
            if digest(path / file) != expected:
                raise ValueError(f"changed {name}/{file}")
        frozen = load(path / "frozen.json")
        if frozen["design.json"] != digest(design):
            raise ValueError("incompatible design")
        for file in ("means.npz", "halves.npz", "top.json", "checks.json"):
            if digest(path / file) != frozen[file]:
                raise ValueError(f"invalid freeze for {file}")
        top = load(path / "top.json")
        unique = np.unique(np.sort(np.concatenate(list(top.values())), axis=1), axis=0)
        if load(path / "complete.json")["retrains"] != {str(s): len(unique) for s in EVALUATION}:
            raise ValueError("incomplete replay")
        with (np.load(path / "means.npz") as avg, np.load(path / "halves.npz") as split,
              np.load(path / "panels.npz") as panels, np.load(path / "outcomes.npz") as changes):
            np.testing.assert_array_equal(changes["seeds"], EVALUATION)
            for m, selection in top.items():
                if m in means or changes[m].shape != (len(EVALUATION), QUERIES):
                    raise ValueError("unexpected outcome panel")
                if panels[m].shape != (len(SCORING), *bank.shape[1:]):
                    raise ValueError("unexpected prediction panel")
                np.testing.assert_array_equal(proponents(avg[m]), selection)
                np.testing.assert_allclose(avg[m], split[m].mean(0), atol=1e-14)
                np.testing.assert_allclose(panels[m].mean(0), avg[m][removed].sum(1), atol=1e-14)
                means[m], halves[m] = avg[m], split[m]
                targets[m], sums[m] = changes[m], panels[m]
    return sums, bank, targets, means, halves


def overlap(a: np.ndarray, b: np.ndarray) -> int:
    return sum(len(set(x) & set(y)) for x, y in zip(proponents(a), proponents(b), strict=True))


def centered(panel: np.ndarray) -> np.ndarray:
    """Remove the mean across queries for each deletion, before ranking."""
    return panel - panel.mean(axis=-1, keepdims=True)


def analyze(root: Path) -> dict:
    sums, bank, targets, means, halves = collect(root)
    scheduled, removal = schedule_bootstrap(sums, bank, targets)
    observed = bank.mean(0)
    centered_target = centered(observed)
    corr = {m: lds(p.mean(0), observed, return_samples=True) for m, p in sums.items()}
    w = weights(QUERIES, BOOTSTRAPS, np.random.default_rng(0))
    query = {m: w @ x.mean(0) for m, x in targets.items()}

    def comparison(m, ref=None):
        def delta(values):
            return values[m] - (values[ref] if ref else 0.)
        result = dict(qld=intervals(delta(targets).mean(), delta(query), delta(removal)))
        if m in corr and (ref is None or ref in corr):
            result["lds"] = intervals(delta({k: v["lds"] for k, v in corr.items()}),
                                      delta({k: v["samples"] for k, v in corr.items()}),
                                      delta(scheduled))
        return result

    methods = {}
    for m, values in means.items():
        choices = proponents(values)
        left, right = halves[m]
        shifted = np.roll(sums[m].mean(0), -1, axis=1)
        specific = centered(sums[m].mean(0))
        methods[m] = dict(absolute=comparison(m), vs_cosine=comparison(m, "cosine"),
                          vs_random=comparison(m, "random")["qld"],
                          shifted_lds=lds(shifted, observed, 0)["lds"],
                          centered_lds=lds(specific, centered_target, 0)["lds"],
                          centered_shift=lds(np.roll(specific, -1, 1), centered_target, 0)["lds"],
                          half_rank=lds(left, right, 0)["lds"], shared=overlap(left, right),
                          unique_examples=len(np.unique(choices)),
                          unique_triples=len(np.unique(np.sort(choices), axis=0)),
                          max_frequency=int(np.bincount(choices.flatten()).max()))
    left_bank, right_bank = np.split(bank, 2)
    agreement = lds(centered(left_bank.mean(0)), centered(right_bank.mean(0)), 0)["lds"]
    return dict(methods=methods, random=comparison("random"), centered_agreement=agreement,
                astra_ggn_shared=overlap(means["astra"], means["ggn"]),
                astra_ggn_rank=lds(means["astra"], means["ggn"], 0)["lds"],
                astra_vs_ekfac=comparison("astra", "ekfac"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive-from", type=Path)
    args = parser.parse_args()
    if args.archive_from:
        for name in JOBS:
            archive(args.archive_from / name, args.root / name, args.root / BASE / "design.json")
    print(json.dumps(analyze(args.root), indent=2, allow_nan=False))
