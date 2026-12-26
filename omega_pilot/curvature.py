"""Matrix-free curvature of a shared linear quaternion readout, in float64."""

from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor
from vggt_omega.utils.rotation import quat_to_mat


@dataclass(frozen=True)
class Curvature:
    """Per-tuple 16x16 blocks between the projection and its transpose."""

    x: Tensor
    blocks: Tensor

    def __call__(self, vectors: Tensor) -> Tensor:
        n, frames, width = self.x.shape
        a = self.x.reshape(n * frames, width)
        projected = (a @ vectors.reshape(width, -1)).reshape(n, frames * 4, -1)
        back = (self.blocks @ projected).reshape(n * frames, -1)
        return (a.T @ back).reshape_as(vectors) / n

    def diagonal(self) -> Tensor:
        """Include cross-frame terms from sharing weights within a tuple."""
        n, frames, _ = self.x.shape
        b = self.blocks.reshape(n, frames, 4, frames, 4)
        return torch.stack([(self.x * (b[:, :, k, :, k] @ self.x)).sum((0, 1))
                            for k in range(4)], dim=1) / n

    def rotate(self, inputs: Tensor) -> tuple[Tensor, "Curvature"]:
        """Output eigenvectors and the operator in the Kronecker basis."""
        n, frames, _ = self.x.shape
        b = self.blocks.reshape(n, frames, 4, frames, 4)
        factor = b.diagonal(dim1=1, dim2=3).sum((0, 3))
        outputs = torch.linalg.eigh(factor).eigenvectors
        rotated = torch.einsum("nfogp,oj,pk->nfjgk", b, outputs, outputs)
        return outputs, Curvature(self.x @ inputs, rotated.reshape_as(self.blocks))

    def eigenbasis(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        """Output factor and corrected diagonal in the Kronecker basis."""
        outputs, op = self.rotate(inputs)
        return outputs, op.diagonal()


def curvature(w: Tensor, x: Tensor, y: Tensor, *, exact: bool = True
              ) -> tuple[Curvature | None, Curvature]:
    """Chain the exact loss Hessian or residual Jacobian Gram through x."""
    q = (x @ w).detach().requires_grad_()
    r = quat_to_mat(q)
    residual = (r[:, 1:] @ r[:, :1].transpose(-1, -2) - y).flatten(1)
    residual = residual / (x.size(1) - 1)**0.5

    def rows(values: Tensor) -> Tensor:
        return torch.stack([torch.autograd.grad(v.sum(), q, retain_graph=True)[0].flatten(1)
                            for v in values.unbind(1)], dim=1)

    hessian = None
    if exact:
        grad, = torch.autograd.grad(residual.square().sum() / 2, q, create_graph=True)
        hessian = Curvature(x, rows(grad.flatten(1)))
    jac = rows(residual)
    return hessian, Curvature(x, jac.mT @ jac)


Operator = Callable[[Tensor], Tensor]


def extremes(op: Operator, size: int, steps: int = 32) -> tuple[float, float]:
    """Deterministic reorthogonalized Krylov Ritz estimates, not bounds."""
    v = torch.randn(size, 1, dtype=torch.float64, generator=torch.Generator().manual_seed(9700))
    basis, products = [], []
    for _ in range(min(size, steps)):
        if v.norm() < 1e-13:
            break
        basis.append(v / v.norm())
        products.append(op(basis[-1]))
        q = torch.cat(basis, dim=1)
        v = products[-1]
        for _ in range(2):
            v = v - q @ (q.T @ v)
    values = torch.linalg.eigvalsh(q.T @ torch.cat(products, dim=1))
    return float(values[0]), float(values[-1])


class SolveError(RuntimeError):
    """Indefinite search direction or unconverged inverse action."""


def solve(op: Operator, rhs: Tensor, damping: float, *, tol: float = 1e-7,
          limit: int = 80) -> tuple[Tensor, dict]:
    """Independent conjugate gradients with a shared matrix multiplication."""
    if damping <= 0 or rhs.ndim != 2 or not torch.isfinite(rhs).all():
        raise ValueError("expected positive damping and finite column vectors")
    scale = rhs.norm(dim=0).clamp_min(torch.finfo(rhs.dtype).tiny)
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    p = r.clone()
    rr = r.square().sum(0)
    iterations = 0
    for _ in range(limit):
        active = rr.sqrt() > tol * scale
        if not active.any():
            break
        ap = op(p) + damping * p
        denom = (p * ap).sum(0)
        if (denom[active] <= 0).any():
            raise SolveError("nonpositive curvature")
        alpha = torch.where(active, rr / denom, 0.)
        x += p * alpha
        r -= ap * alpha
        updated = r.square().sum(0)
        p = r + p * torch.where(active, updated / rr, 0.)
        rr = updated
        iterations += 1
    error = ((op(x) + damping * x - rhs).norm(dim=0) / scale).max()
    if not torch.isfinite(error) or error > tol * 1.01:
        raise SolveError(f"relative residual {float(error)} after {iterations} steps")
    return x, dict(iterations=iterations, residual=float(error))
