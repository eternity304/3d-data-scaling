"""Reproduce patch, flow and camera diagnostics from the small CPU archive."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .stage1_report import SHAPE, consistency, positive, resample, summarize

SEEDS = (74001, 74002)
LAYERS = ("embed", "position", "local1", "cross1", "local2", "cross2",
          "local3", "cross3", "local4", "norm", "attention1", "attention2", "attention3")
CAMERA = ("local1", "cross1", "local2", "cross2", "local3", "cross3", "local4", "cross4", "norm")
CHANCE = 1/64


def ordering(motion):
    paths = motion.reshape(SHAPE)
    return np.stack([positive(np.diff(paths, axis=axis)).reshape(len(paths), -1).mean(1)
                     for axis in (3, 4)], axis=1)


def screen(far, swap, init, draws):
    margins = dict(chance=far-CHANCE, mismatch=far-swap, initialization=far-init)
    checks = {k: summarize(v, draws) for k, v in margins.items()}
    return dict(accuracy=summarize(far, draws), margins=checks,
                passed=all(s["low"] > 0 for s in checks.values()))


def verify_tokens(data, design, prior: Path):
    old = json.loads((prior/"design.json").read_text())
    if old["measurements"] != design["panel"]:
        raise ValueError("different source panel")
    with np.load(prior/"measurements.npz") as z:
        expected = np.stack([z["travel_contrast"], z["turn_contrast"]], axis=1)
    rows = {r["file"]: i for i, r in enumerate(old["runs"]) if r["mixed"]}
    for tag, file, _ in design["states"]:
        if file:
            np.testing.assert_allclose(data[tag+"/same/norm/contrast"], expected[rows[file]],
                                       rtol=1e-5, atol=1e-6)


def read_archive(folder: Path) -> tuple[dict, dict]:
    design = json.loads((folder/"design.json").read_text())
    source = folder/"retrieval.npz"
    if hashlib.sha256(source.read_bytes()).hexdigest() != design["sha256"]:
        raise ValueError("changed measurements")
    with np.load(source) as z:
        data = {k: z[k].astype(float) for k in z}
    return design, data


def detail_report(folder: Path, design: dict, data: dict) -> dict:
    reference, previous = read_archive(folder.parent/"retrieval-28493")
    if design["panel"] != reference["panel"] or design["groups"] != reference["groups"]:
        raise ValueError("changed panel")
    for field in ("counts", "axes", "same"):
        np.testing.assert_array_equal(data[field], previous[field])
    draws = resample(data["axes"])
    far = design["groups"].index("far")
    count = data["counts"][:, far]
    layers = [key for key in LAYERS if not key.startswith("attention")]
    heads = [f"attention{i}_head{h}" for i in (1, 2, 3) for h in (1, 2, 3, 4)]
    result = {}
    for name in layers+heads:
        stats = {}
        for seed in SEEDS:
            def rate(size, mode):
                return data[f"{seed}_{size}/{mode}/{name}/hits"][:, far]/count

            intact, swapped = rate(2000, "same"), rate(2000, "swap")
            initial = rate(0, "same")
            stats[str(seed)] = dict(intact=intact, swapped=swapped, initial=initial,
                                    texture_gap=intact-swapped, training_gap=intact-initial)
        stats["both"] = {k: (stats["74001"][k]+stats["74002"][k])/2 for k in stats["74001"]}
        result[name] = {tag: {k: summarize(v, draws) for k, v in block.items()}
                        for tag, block in stats.items()}
    return result


def report(folder: Path) -> dict:
    design, data = read_archive(folder)
    if design.get("detail"):
        return detail_report(folder, design, data)
    verify_tokens(data, design, folder.parent/"stage1-28470")
    counts, axes = data["counts"], data["axes"]
    groups = design["groups"]
    if np.any(counts <= 0) or not np.all(counts[:, 0] == counts[:, 1:].sum(1)):
        raise ValueError("invalid query bins")
    draws = resample(axes)
    far = groups.index("far")

    def average(x):
        return {name: float(value) for name, value in zip(groups, x.mean(0), strict=True)}

    def accuracy(tag, mode, layer):
        hits = data[f"{tag}/{mode}/{layer}/hits"]
        if not (np.isfinite(hits).all() and np.all((0 <= hits) & (hits <= counts+1.e-6))):
            raise ValueError("invalid credit")
        return hits/counts

    def layer_stats(tags, layer):
        intact = np.mean([accuracy(t, "same", layer) for t in tags], axis=0)
        swapped = np.mean([accuracy(t, "swap", layer) for t in tags], axis=0)
        delta = intact[:, far]-swapped[:, far]
        result = dict(intact=average(intact), mismatch=average(swapped),
                      far=summarize(intact[:, far], draws), texture_gap=summarize(delta, draws))
        if "control" not in tags:
            init = np.mean([accuracy(t.split("_")[0]+"_0", "same", layer) for t in tags], axis=0)
            result["training_gap"] = summarize(intact[:, far]-init[:, far], draws)
        for mode in ("same", "swap"):
            rates = np.mean([ordering(data[f"{t}/{mode}/{layer}/motion"]) for t in tags], axis=0)
            result["flow_"+mode] = [summarize(rates[:, k], draws) for k in range(2)]
        return result

    rows = {}
    for size in (0, 200, 2000):
        tags = [f"{seed}_{size}" for seed in SEEDS]
        layers = {layer: layer_stats(tags, layer) for layer in LAYERS}
        camera = {}
        for tag in tags:
            values = {}
            for layer in CAMERA:
                values[layer] = {mode: [consistency(c, axes) for c in
                                        data[f"{tag}/{mode}/{layer}/contrast"]]
                                 for mode in ("same", "swap")}
            camera[tag] = values
        rows[str(size)] = dict(layers=layers, camera=camera)
    checks = {}
    for seed in SEEDS:
        checks[str(seed)] = screen(accuracy(f"{seed}_2000", "same", "norm")[:, far],
                                   accuracy(f"{seed}_2000", "swap", "norm")[:, far],
                                   accuracy(f"{seed}_0", "same", "norm")[:, far], draws)
    return dict(passed=all(c["passed"] for c in checks.values()), checks=checks,
                counts=dict(zip(groups, counts.sum(0).astype(int).tolist(), strict=True)),
                identity=average(data["same"]/counts), models=rows,
                controls={layer: layer_stats(["control"], layer) for layer in ("rgb", "votes")})


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
