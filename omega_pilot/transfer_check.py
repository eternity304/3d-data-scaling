"""Contrast the same frozen heads on synthetic development and real references."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from vggt_omega.utils.rotation import quat_to_mat

from .eth3d_benchmark import digest
from .rotation import readout
from .specificity import design
from .specificity_run import inputs


def check(runs: Path, archive: Path) -> dict:
    audit = json.loads((archive/"audit.json").read_text())
    prepared = runs / audit["prepare"]
    seal = json.loads((archive/"seal.json").read_text())
    if digest(prepared/"heads.pt") != seal["heads.pt"] or digest(archive/"metrics.npz") != audit["scores"]:
        raise ValueError("unverified head or report")
    heads = torch.load(prepared/"heads.pt", weights_only=True, map_location="cpu")
    data = inputs(runs, design())
    torch.testing.assert_close(heads["initial"], data.weights, atol=0, rtol=0)
    params = torch.cat([data.weights[None], heads["updates"].flatten(0, 1)])
    measurements = [readout(w, data.qx[None], data.qy[None]) for w in params.split(32)]
    result = {}
    for name, parts in zip(("chord_loss", "anchor_deg"), zip(*measurements), strict=True):
        values = torch.cat(parts).mean(1).numpy()
        result[name] = dict(initial=float(values[0]), adapted_mean=float(values[1:].mean()),
                            minimum=float(values[1:].min()), maximum=float(values[1:].max()),
                            lower=int((values[1:] < values[0]).sum()), total=len(params)-1)
    # Control for the earlier anchor-only convention with an all-pair comparison.
    first, second = torch.triu_indices(data.qx.shape[1], data.qx.shape[1], offset=1)
    identity = torch.eye(3, dtype=data.qy.dtype).expand(len(data.qy), 1, 3, 3)
    target = torch.cat([identity, data.qy], 1)
    relative = target[:, second] @ target[:, first].mT
    errors = []
    for block in params.split(32):
        poses = quat_to_mat(torch.einsum("qfc,bck->bqfk", data.qx, block))
        residual = (poses[:, :, second] @ poses[:, :, first].mT) @ relative.mT
        sine = (residual-residual.mT).norm(dim=(-2, -1))/8**.5
        cosine = (residual.diagonal(dim1=-2, dim2=-1).sum(-1)-1)/2
        errors.append(torch.atan2(sine, cosine).rad2deg().mean((1, 2)))
    angle = torch.cat(errors).numpy()
    result["all_pair_deg"] = dict(initial=float(angle[0]), adapted_mean=float(angle[1:].mean()),
                                   minimum=float(angle[1:].min()), maximum=float(angle[1:].max()),
                                   lower=int((angle[1:] < angle[0]).sum()), total=len(params)-1)
    with np.load(archive/"metrics.npz") as raw:
        for idx, label in ((0, "official"), (4, "so3")):
            gaps = raw["values"][..., idx] - raw["frozen"][:, None, None, idx]
            result[label] = dict(minimum_increase=float(gaps.min()),
                                 higher=int((gaps > 0).sum()), total=gaps.size)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(check(*map(Path, sys.argv[1:])), allow_nan=False, indent=2))
