"""Rotation-only updates with one independent quaternion projection per assignment."""

import torch
from torch import Tensor
from vggt_omega.utils.rotation import quat_to_mat

from .run import RATES


def readout(weights: Tensor, features: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Return squared chord loss and mean relative angle per arm and scene.

    Axes are arm, scene, frame, channel. Features include a constant for bias.
    """
    rotations = quat_to_mat(torch.einsum("asfc,acq->asfq", features, weights))
    relative = rotations[:, :, 1:] @ rotations[:, :, :1].transpose(-2, -1)
    residual = relative @ target.transpose(-2, -1)
    sine = torch.linalg.vector_norm(residual - residual.transpose(-2, -1), dim=(-2, -1)) / 8**0.5
    cosine = (residual.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    loss = (relative - target).square().sum((-2, -1)).mean(-1) / 2
    return loss, torch.atan2(sine, cosine).rad2deg().mean(-1)


def optimizer(weights: Tensor, method: str) -> torch.optim.Optimizer:
    cls = {"sgd": torch.optim.SGD, "adamw": torch.optim.AdamW}[method]
    return cls([weights], lr=RATES[method], weight_decay=0.0, foreach=False)


def gradients(data: dict) -> tuple[Tensor, Tensor]:
    """Separate per-example training gradients from the scoring-query gradient."""
    w = data["weights"].repeat(40, 1, 1).requires_grad_()
    loss, angle = readout(w, data["features"][:, None], data["target"][:, None])
    g, = torch.autograd.grad(loss[:32].sum() + angle[32:36].mean(), w)
    return g[:32], g[32:36].sum(0)


def forecast(data: dict, indices: Tensor, method: str, other_query: Tensor) -> dict:
    """Predict using initial gradients only. Simulate moments in batch order."""
    g, query = gradients(data)
    w = data["weights"].repeat(len(indices), 1, 1)
    opt = optimizer(w, method)
    predictions = {}
    for step, batch in enumerate(indices.unbind(1), 1):
        w.grad = g[batch].mean(1)
        opt.step()
        if step not in (1, 4):
            continue
        selected = indices[:, :step].flatten(1)
        delta = data["weights"] - w
        scores = {
            "visibility": data["visibility"][selected].mean(1),
            "yaw": data["yaw"][selected].mean(1),
            "norm": g.flatten(1).norm(dim=1)[selected].mean(1),
            "dot": (g * query).sum((1, 2))[selected].mean(1),
            "matched": (delta * query).sum((1, 2)),
            "other_query": (delta * other_query).sum((1, 2)),
        }
        predictions[str(step)] = {k: v.tolist() for k, v in scores.items()}
    return predictions


def intervene(data: dict, indices: Tensor, method: str) -> dict:
    """Recompute gradients at each step. No averaging across different arms."""
    w = data["weights"].repeat(len(indices), 1, 1).requires_grad_()
    opt = optimizer(w, method)
    measured = {}
    for step, batch in enumerate(indices.unbind(1), 1):
        opt.zero_grad(set_to_none=True)
        loss, _ = readout(w, data["features"][batch], data["target"][batch])
        loss.mean(1).sum().backward()
        opt.step()
        if step in (1, 4):
            with torch.no_grad():
                _, angles = readout(w, data["features"][None, 32:], data["target"][None, 32:])
                measured[str(step)] = angles.tolist()
    return measured
