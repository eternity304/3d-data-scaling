"""Local AdamW deletion sensitivity using gradients fixed at the initial weights."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Response:
    """Derivative of summed bias-corrected updates with respect to each batch gradient."""

    numerator: np.ndarray
    denominator: np.ndarray

    @property
    def full(self) -> np.ndarray:
        return self.numerator + self.denominator


def coefficients(steps: int, decay: float) -> np.ndarray:
    """Lower triangular weights for a bias-corrected exponential average."""
    if steps < 1 or not 0 <= decay < 1:
        raise ValueError("invalid moment")
    lag = np.arange(steps)[:, None] - np.arange(steps)
    weights = np.tril(decay ** np.maximum(lag, 0))
    return weights / weights.sum(axis=1, keepdims=True)


def response(batch: np.ndarray, eps: float = 1e-8) -> Response:
    """Differentiate sum_t m_hat[t]/(sqrt(v_hat[t])+eps), coordinate by coordinate."""
    if batch.ndim != 2 or not np.isfinite(batch).all() or eps <= 0:
        raise ValueError("invalid batch gradients")
    a, b = coefficients(len(batch), .9), coefficients(len(batch), .999)
    m = a @ batch
    rms = np.sqrt(b @ (batch**2))
    inverse = 1 / (rms + eps)
    # Zero RMS implies all previous gradients and the numerator are zero.
    normalized = np.divide(m, rms, out=np.zeros_like(m), where=rms > 0)
    return Response(a.T @ inverse, -batch * (b.T @ (normalized * inverse**2)))


def project(grad: np.ndarray, query: np.ndarray, batches: np.ndarray,
            sensitivity: np.ndarray, lr: float) -> np.ndarray:
    """Positive scores predict higher loss after removal. Return epoch × tuple × query."""
    steps, size = batches.shape
    epochs, remainder = divmod(steps * size, len(grad))
    if remainder or not epochs or len(grad) % size:
        raise ValueError("expected whole epochs with equal batches")
    ids = batches.reshape(epochs, -1)
    if not (np.sort(ids, axis=1) == np.arange(len(grad))).all():
        raise ValueError("a tuple must occur once per epoch")
    if sensitivity.shape != (steps, grad.shape[1]):
        raise ValueError("response shape mismatch")
    per_tuple = np.empty((epochs, len(grad), len(query)))
    for e, epoch in enumerate(ids):
        # Each example contributes grad_i / batch_size to its observed step.
        step = e * (len(grad)//size)
        block = sensitivity[step:step+len(grad)//size]
        weighted = grad[epoch].reshape(len(block), size, -1) * block[:, None, :]
        per_tuple[e, epoch] = (lr/size) * (weighted.reshape(len(grad), -1) @ query.T)
    return per_tuple


def predict(grad: np.ndarray, query: np.ndarray, schedules: np.ndarray,
            removed: np.ndarray, lr: float) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute controls from schedule information only, without measured outcomes."""
    if len(schedules) < 2:
        raise ValueError("need independent orders for timing control")
    derivatives = [response(grad[s].mean(1)) for s in schedules]
    full = np.stack([d.full for d in derivatives])
    variants = dict(matched=full, timing=(full.sum(0)-full)/(len(full)-1),
                    numerator=np.stack([d.numerator for d in derivatives]),
                    no_position=np.broadcast_to(full.mean(1, keepdims=True), full.shape))
    predictions = {}
    for name, variant in variants.items():
        epochs = np.stack([project(grad, query, s, d, lr)[:, removed].sum(2)
                           for s, d in zip(schedules, variant, strict=True)])
        predictions[name] = epochs.sum(1)
        if name == "matched":
            contributions = epochs
    predictions["wrong_order"] = np.roll(predictions["matched"], -1, axis=0)
    return predictions, contributions
