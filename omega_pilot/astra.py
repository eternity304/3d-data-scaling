"""Full-batch ASTRA-IF (Wang et al., 2025, Eq. 5) for the quaternion head."""

import torch
from torch import Tensor

from .benchmark import checkpoints, timed
from .curvature import Curvature, curvature, extremes
from .tda_run import Data, gradient_matrix


def astra(ggn: Curvature, inputs: Tensor, g: Tensor, q: Tensor, damping: float,
          refinements: int = 16) -> tuple[Tensor, Tensor, dict]:
    """Start from zero with a unit step, then refine in the EK-FAC basis."""
    if damping <= 0 or refinements < 0:
        raise ValueError("positive damping and nonnegative iteration count required")
    outputs, op = ggn.rotate(inputs)

    def rotate(values):
        return (inputs.T @ (values.reshape(-1, len(inputs), 4) @ outputs)).flatten(1)

    train = rotate(g)
    rhs = rotate(q).T.contiguous()
    inverse = (op.diagonal().reshape(-1, 1) + damping).reciprocal()
    root = inverse.sqrt()

    def system(v):
        return op(v) + damping * v

    _, high = extremes(lambda v: root * system(root * v), len(rhs))
    rate = min(1., .9 / high)
    solution = inverse * rhs
    first = train @ solution / len(g)
    residuals = []
    for step in range(refinements + 1):
        residual = rhs - system(solution)
        relative = residual.norm(dim=0) / rhs.norm(dim=0).clamp_min(1e-30)
        residuals.append(float(relative.max()))
        if step < refinements:
            solution += rate * inverse * residual
    scores = train @ solution / len(g)
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite ASTRA influence")
    return scores, first, dict(rate=rate, preconditioned_max=high, residuals=residuals)


def score_astra(data: Data, batches: Tensor, inputs: Tensor, damping: float,
                reference: Tensor) -> tuple[dict, dict]:
    """Check the first iterate against the independently scored EK-FAC panel."""
    seconds = {}
    with timed(seconds, "path"):
        w = checkpoints(data, batches)[-1].w
    with timed(seconds, "final_gradients"):
        g = gradient_matrix(w, data.x, data.y)
        q = gradient_matrix(w, data.qx, data.qy)
    with timed(seconds, "ggn_blocks"):
        _, ggn = curvature(w, data.x, data.y, exact=False)
    with timed(seconds, "astra"):
        values, first, info = astra(ggn, inputs, g, q, damping)
    torch.testing.assert_close(first, reference, rtol=1e-9, atol=1e-12)
    info.update(seconds=seconds, damping=damping,
                ekfac_max_error=float((first-reference).abs().max()))
    return {"astra": values.numpy()}, info
