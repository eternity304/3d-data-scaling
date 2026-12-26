"""Replay frozen quaternion projections against the three real references."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from eval import metrics
from vggt_omega.utils.rotation import quat_to_mat

from .balanced_run import write
from .eth3d_benchmark import REFERENCE, digest, target_digest
from .selection import SEEDS
from .pose_audit import orthogonal, rotation_error


def evaluate(poses: np.ndarray, target: np.ndarray) -> list[float]:
    rotation, translation = metrics.pose_errors(poses, target)
    if rotation.shape != (45,) or not np.isfinite([rotation, translation]).all():
        raise ValueError("expected 45 finite pairwise errors")
    auc = metrics.pose_metrics(rotation, translation)
    return [float(rotation.mean()), float(translation.mean()), auc["AUC@3"], auc["AUC@30"]]


def run(root: Path, prepared: Path, cache: Path, output: Path) -> None:
    torch.set_num_threads(1)
    record = json.loads((cache/"complete.json").read_text())
    if (record["seal"] != digest(prepared/"seal.json") or
            set(record["quaternion_checks"]) != set(REFERENCE)):
        raise ValueError("unexpected cache")
    panel = json.loads(Path("research/eth3d-panel.json").read_text())
    seal = json.loads((prepared/"seal.json").read_text())
    for name in ("policies.json", "heads.pt"):
        if digest(prepared/name) != seal[name]:
            raise ValueError("changed policy")
    spec = json.loads((prepared/"policies.json").read_text())
    heads = torch.load(prepared/"heads.pt", weights_only=True, map_location="cpu")
    weights = torch.cat([heads["initial"][None], heads["updates"].flatten(0, 1)])
    rows, frozen, initial, checks = [], [], [], {}
    controls = {}
    for scene in REFERENCE:
        with np.load(root/scene/"targets.npz") as labels:
            target = labels["poses"]
        if target_digest(target) != panel["targets"][scene]:
            raise ValueError("camera labels changed")
        data = torch.load(cache/f"{scene}.pt", weights_only=True, map_location="cpu")
        torch.testing.assert_close(data["weights"].double(), heads["initial"], atol=0, rtol=0)
        raw = data["poses"].double()
        poses = raw.repeat(len(weights), 1, 1, 1)
        poses[..., :3] = quat_to_mat(data["x"].double() @ weights)
        checks[scene] = float((poses[0]-raw).abs().max())
        torch.testing.assert_close(poses[0], raw, rtol=1e-4, atol=1e-5)
        proper = orthogonal(target)
        controls[scene] = dict(raw_identity=evaluate(target, target)[0],
                               corrected_identity=evaluate(proper, proper)[0],
                               atan2_identity=float(rotation_error(target, target)),
                               orthogonality_error=float(np.max(np.abs(proper-target))))
        frozen.append([*evaluate(raw.numpy(), target), float(rotation_error(raw.numpy(), target))])
        measures = np.column_stack(([evaluate(p, target) for p in poses.numpy()],
                                    rotation_error(poses.numpy(), target)))
        initial.append(measures[0])
        rows.append(measures[1:].reshape(len(SEEDS), len(spec["choices"]), 5))
    output.mkdir(exist_ok=False)
    np.savez_compressed(output/"metrics.npz", values=np.stack(rows), initial=initial,
                        frozen=frozen, policies=list(spec["choices"]), seeds=SEEDS,
                        scenes=REFERENCE, columns=["rotation", "translation", "AUC@3", "AUC@30", "rotation_so3"])
    write(output/"audit.json", dict(max_matrix_error=checks, identity=controls, extract=cache.name,
                                    prepare=prepared.name, scores=digest(output/"metrics.npz"),
                                    policies=seal["policies.json"], targets={k: panel["targets"][k]
                                                                            for k in REFERENCE}))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
