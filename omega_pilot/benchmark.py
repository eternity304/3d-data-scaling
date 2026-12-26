"""Stage 2.5 scoring. No removal outcomes enter this module."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .curvature import Curvature, SolveError, curvature, extremes, solve
from .rotation import optimizer, readout
from .run import RATES
from .tda_run import Data, gradient_matrix

LR = RATES["adamw"]
SEGMENT = 8


@contextmanager
def timed(seconds: dict, key: str):
    start = perf_counter()
    yield
    seconds[key] = seconds.get(key, 0.) + perf_counter() - start


@dataclass(frozen=True)
class Checkpoint:
    w: Tensor
    inverse_scale: Tensor


def checkpoints(data: Data, batches: Tensor) -> list[Checkpoint]:
    """Recreate the intact path, saving epoch ends and mean Adam scales."""
    if len(batches) % SEGMENT:
        raise ValueError("partial epoch")
    w = data.weights[None].clone().requires_grad_()
    opt = optimizer(w, "adamw")
    group = opt.param_groups[0]
    scale = torch.zeros_like(w)
    result = []
    for step, ids in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        readout(w, data.x[None, ids], data.y[None, ids])[0].mean().backward()
        opt.step()
        variance = opt.state[w]["exp_avg_sq"] / (1 - group["betas"][1]**step)
        scale += (variance.sqrt() + group["eps"]).reciprocal()
        if step % SEGMENT == 0:
            result.append(Checkpoint(w[0].detach().clone(), scale.flatten() / SEGMENT))
            scale.zero_()
    return result


def activation(data: Data) -> Tensor:
    def descriptor(x):
        return normalize(x[:, 1:, :-1].mean(1) - x[:, 0, :-1])
    return descriptor(data.x) @ descriptor(data.qx).T


def projected_kernel(g: Tensor, q: Tensor, seed: int, width: int = 64) -> Tensor:
    """TRAK-style regression kernel with unit output-to-loss factor."""
    rng = torch.Generator().manual_seed(seed)
    proj = torch.randn(g.size(1), width, generator=rng, dtype=g.dtype) / width**0.5
    z = g @ proj
    gram = z.T @ z
    gram.diagonal().add_(1e-4 * gram.trace() / width)
    return z @ torch.linalg.solve(gram, (q @ proj).T)


def segment_response(h: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
    """Diagonal SOURCE adaptation, continuous limit at zero curvature."""
    duration = SEGMENT * LR * scale
    exponent = -duration * h
    return exponent.exp(), torch.where(h == 0, duration, -exponent.expm1() / h)


def ekfac(ggn: Curvature, inputs: Tensor, g: Tensor, q: Tensor, damping: float) -> Tensor:
    outputs, diag = ggn.eigenbasis(inputs)

    def rotate(values):
        return (inputs.T @ (values.reshape(-1, len(inputs), 4) @ outputs)).flatten(1)

    return (rotate(g) / (diag.flatten() + damping)) @ rotate(q).T / len(g)


def verify_hvp(data: Data, w: Tensor, op: Curvature) -> float:
    """Independent reverse-over-reverse derivative of the production loss."""
    param = w.clone().requires_grad_()
    objective = readout(param[None], data.x[None], data.y[None])[0].mean()
    grad, = torch.autograd.grad(objective, param, create_graph=True)
    direction = torch.randn(w.shape, dtype=w.dtype, generator=torch.Generator().manual_seed(9800))
    expected, = torch.autograd.grad((grad * direction).sum(), param)
    actual = op(direction.reshape(-1, 1)).reshape_as(w)
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
    return float((actual - expected).abs().max())


def influence(h: Curvature, ggn: Curvature, g: Tensor, q: Tensor, inputs: Tensor,
              seconds: dict, info: dict) -> dict[str, Tensor]:
    with timed(seconds, "spectrum"):
        low, high = extremes(h, g.size(1))
        _, scale = extremes(ggn, g.size(1))
    base = max(.001 * scale, -1.5 * low, 1e-12)
    info.update(h_min=low, h_max=high, ggn_max=scale, attempts=[])
    for multiplier in (1, 10, 100):
        damping = base * multiplier
        result, checks = {}, {}
        try:
            for key, op, shift in (("hvp", h, damping), ("ggn", ggn, damping),
                                   ("hvp10", h, 10*damping)):
                with timed(seconds, key):
                    dual, checks[key] = solve(op, q.T.contiguous(), shift)
                    result[key] = g @ dual / len(g)
        except SolveError as error:
            info["attempts"].append(dict(damping=damping, error=str(error)))
            continue
        with timed(seconds, "ekfac"):
            result["ekfac"] = ekfac(ggn, inputs, g, q, damping)
        info.update(damping=damping, cg=checks)
        return result
    raise SolveError("damping retries exhausted")


def score(data: Data, batches: Tensor, inputs: Tensor, seed: int) -> tuple[dict, dict]:
    """All scores predict an increase in query loss on deletion."""
    seconds = {}
    info = dict(seconds=seconds)
    with timed(seconds, "path"):
        path = checkpoints(data, batches)
    result = {}
    for index in reversed(range(len(path))):
        state = path[index]
        final = index == len(path) - 1
        with timed(seconds, "final_gradients" if final else "earlier_gradients"):
            g = gradient_matrix(state.w, data.x, data.y)
            q = gradient_matrix(state.w, data.qx, data.qy)
        with timed(seconds, "tracin"):
            dot = g @ q.T
            result["tracin"] = result.get("tracin", 0.) + LR * dot
        with timed(seconds, "final_blocks" if final else "earlier_blocks"):
            h, ggn = curvature(state.w, data.x, data.y, exact=final)
        if final:
            info["mean_gradient_norm"] = float(g.mean(0).norm())
            info["hvp_max_error"] = verify_hvp(data, state.w, h)
            result["dot"] = dot
            with timed(seconds, "cosine"):
                result["cosine"] = normalize(g) @ normalize(q).T
            with timed(seconds, "trak"):
                result["trak"] = projected_kernel(g, q, 10100 + seed)
            result.update(influence(h, ggn, g, q, inputs, seconds, info))
            dual = q.T
        with timed(seconds, "source"):
            decay, gain = segment_response(ggn.diagonal().flatten(), state.inverse_scale)
            term = (g * gain) @ dual / len(g)
            result["source"] = result.get("source", 0.) + term
            dual = decay[:, None] * dual
    if not all(torch.isfinite(v).all() for v in result.values()):
        raise ValueError("invalid influence score")
    return {key: val.numpy() for key, val in result.items()}, info
