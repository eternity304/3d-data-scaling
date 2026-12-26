"""Exact differentiable last-layer unroll and independently retrained removal bank."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from .balanced_run import write
from .regimes import STUDIES, configurations
from .rotation import optimizer, readout
from .run import RATES
from .tda_design import K, N, SEEDS, order, proponents, removals, split


@dataclass(frozen=True)
class Data:
    weights: Tensor
    x: Tensor
    y: Tensor
    qx: Tensor
    qy: Tensor


def load(root: Path) -> tuple[Data, dict]:
    caches, views = {}, {}
    for p in STUDIES:
        caches[p] = torch.load(root / f"cache-{p}.pt", weights_only=True, map_location="cpu")
        views[p] = json.loads((root / f"inputs-{p}.json").read_text())["views"]
        for row, expected in zip(views[p], configurations(p), strict=True):
            if any(row[k] != v for k, v in asdict(expected).items()):
                raise ValueError("unrecognized split")
    w = caches[STUDIES[0]]["weights"]
    if any(not torch.equal(w, data["weights"]) for data in caches.values()):
        raise ValueError("checkpoint mismatch")
    train, query = split()

    def gather(ids, key):
        return torch.stack([caches[p][key][i] for p, i in ids]).double()

    data = Data(w.double(), gather(train, "features"), gather(train, "target"),
                gather(query, "features"), gather(query, "target"))
    return data, dict(train=train, query=query, orders={s: order(s).tolist() for s in SEEDS},
                      removed=removals().tolist(), lr=RATES["adamw"], torch=torch.__version__)


def train(data: Data, batches: Tensor, scale: Tensor) -> Tensor:
    """Differentiate only when the example weights require gradients."""
    meta = scale.requires_grad
    w = data.weights[None].expand(len(scale), -1, -1).requires_grad_()
    m, v = torch.zeros_like(w), torch.zeros_like(w)
    for step, idx in enumerate(batches, 1):
        loss, _ = readout(w, data.x[None, idx], data.y[None, idx])
        objective = (scale[:, idx] * loss).mean(1).sum()
        g, = torch.autograd.grad(objective, w, create_graph=meta)
        m = .9*m + .1*g
        v = .999*v + .001*g.square()
        denom = (v / (1 - .999**step)).sqrt() + 1e-8
        w = w - RATES["adamw"] * (m / (1 - .9**step)) / denom
        if not meta:
            w = w.detach().requires_grad_()
    return w if meta else w.detach()


def reference(data: Data, batches: Tensor, scale: Tensor) -> Tensor:
    """Separate PyTorch optimizer path for factual and deletion outcomes."""
    w = data.weights.repeat(len(scale), 1, 1).requires_grad_()
    opt = optimizer(w, "adamw")
    for idx in batches:
        opt.zero_grad(set_to_none=True)
        loss, _ = readout(w, data.x[None, idx], data.y[None, idx])
        (scale[:, idx] * loss).mean(1).sum().backward()
        opt.step()
    return w.detach()


def query_loss(data: Data, w: Tensor) -> Tensor:
    return readout(w, data.qx[None], data.qy[None])[0]


def gradient_matrix(w: Tensor, x: Tensor, y: Tensor) -> Tensor:
    weights = w.detach().repeat(len(x), 1, 1).requires_grad_()
    loss, _ = readout(weights, x[:, None], y[:, None])
    grad, = torch.autograd.grad(loss.sum(), weights)
    return grad.flatten(1)


def scores(data: Data, batches: Tensor) -> tuple[dict, dict]:
    ones = torch.ones(1, len(data.x), dtype=data.x.dtype)
    alpha = ones.clone().requires_grad_()
    final = train(data, batches, alpha)
    oracle = reference(data, batches, ones)
    torch.testing.assert_close(final.detach(), oracle, rtol=1e-10, atol=1e-12)
    losses = query_loss(data, final)[0]
    derivatives = [torch.autograd.grad(loss, alpha, retain_graph=True)[0][0] for loss in losses]
    trajectory = -torch.stack(derivatives, dim=1)
    # Central differences in three independent directions, checked across all queries.
    directions = torch.eye(len(data.x), dtype=ones.dtype)[[0, len(data.x)//2, len(data.x)-1]]
    analytic = directions @ trajectory
    # Retain the coarse result for diagnostics. Reduce truncation error on curved paths.
    errors = {}
    for eps in (1e-4, 1e-5, 2.5e-6):
        weights = reference(data, batches, torch.cat([ones-eps*directions, ones+eps*directions]))
        minus, plus = query_loss(data, weights).chunk(2)
        numerical = (minus-plus)/(2*eps)
        errors[str(eps)] = float((analytic-numerical).abs().max())
    torch.testing.assert_close(analytic, numerical, rtol=1e-4, atol=1e-10)
    verify = dict(max_weight_error=float((final.detach()-oracle).abs().max()),
                  max_derivative_error=errors[str(eps)], step_errors=errors)
    g = gradient_matrix(oracle, data.x, data.y)
    q = gradient_matrix(oracle, data.qx, data.qy)
    methods = dict(trajectory=trajectory, dot=g @ q.T, cosine=normalize(g) @ normalize(q).T,
                   norm=g.norm(dim=1, keepdim=True).expand(-1, len(q)),
                   wrong_query=trajectory.roll(-1, dims=1))
    return {k: v.numpy() for k, v in methods.items()}, verify


def replay(data: Data, batches: Tensor, top: dict, *, removed: np.ndarray | None = None) -> dict:
    """Reuse identical deletion sets within a seed, retaining all query readouts."""
    if removed is None:
        removed = removals()
    ids = np.concatenate([removed, *top.values()])
    if (ids.shape[1] != K or ids.min() < 0 or ids.max() >= N or
            (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()):
        raise ValueError("invalid deletion bank")
    masks = torch.ones(1+len(ids), N, dtype=data.x.dtype)
    masks[1:].scatter_(1, torch.from_numpy(ids), 0.)
    unique, index = torch.unique(masks, dim=0, return_inverse=True)
    losses = torch.cat([query_loss(data, reference(data, batches, block))
                        for block in unique.split(16)])[index]
    intact = losses[0]
    change = losses[1:] - intact
    bank = change[:len(removed)]
    targeted = change[len(bank):].reshape(len(top), len(data.qx), len(data.qx))
    return dict(intact=intact.tolist(), bank=bank.tolist(), retrains=len(unique)-1,
                targeted={k: row.diagonal().tolist() for k, row in zip(top, targeted, strict=True)})


def run(root: Path, output: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output.mkdir(exist_ok=False)
    data, manifest = load(root)
    write(output / "design.json", manifest)
    values, verification = scores(data, torch.from_numpy(order(SEEDS[0])))
    top = {k: proponents(x) for k, x in values.items()}
    np.savez_compressed(output / "scores.npz", **values)
    write(output / "checks.json", verification)
    write(output / "top.json", {k: v.tolist() for k, v in top.items()})
    print("Verified and froze all scores", verification, flush=True)
    for seed in SEEDS:
        result = replay(data, torch.from_numpy(order(seed)), top)
        write(output / f"seed-{seed}.json", result)
        print("Finished", seed, result["retrains"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
