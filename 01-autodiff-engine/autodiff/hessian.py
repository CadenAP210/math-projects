"""Second-order tools built on double backward."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from autodiff.tensor import Tensor, grad


def hvp(loss_fn: Callable[[], Tensor], params: Sequence[Tensor], vectors: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Hessian-vector product H·v, computed as ∇(∇L · v) without ever forming H."""
    grads = grad(loss_fn(), params, create_graph=True)
    directional = sum((g * Tensor(v)).sum() for g, v in zip(grads, vectors))
    return [g.data for g in grad(directional, params)]


def top_hessian_eigenvalue(
    loss_fn: Callable[[], Tensor],
    params: Sequence[Tensor],
    iters: int = 20,
    seed: int | None = None,
) -> float:
    """Estimate the Hessian eigenvalue of largest magnitude by power iteration on H·v."""
    rng = np.random.default_rng(seed)
    v = [rng.normal(size=p.shape) for p in params]
    v = _normalize(v)
    eigenvalue = 0.0
    for _ in range(iters):
        hv = hvp(loss_fn, params, v)
        eigenvalue = float(sum(np.vdot(a, b) for a, b in zip(v, hv)))
        v = _normalize(hv)
    return eigenvalue


def _normalize(vectors: list[np.ndarray]) -> list[np.ndarray]:
    norm = np.sqrt(sum(float(np.vdot(x, x)) for x in vectors))
    return [x / norm for x in vectors]
