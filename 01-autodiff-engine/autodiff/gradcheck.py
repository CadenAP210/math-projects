"""Finite-difference gradient checking."""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from autodiff.tensor import Tensor, no_grad


def gradcheck(fn: Callable[..., Tensor], inputs: Sequence[np.ndarray], h: float = 1e-6) -> float:
    """Return the max error between backprop and central differences over every input element.

    The error for each element is |analytic − numeric| / max(1, |analytic|, |numeric|):
    relative for large gradients, absolute near zero, where a pure relative error
    would blow up on round-off.
    """
    arrays = [np.array(x, dtype=np.float64) for x in inputs]
    tensors = [Tensor(a, requires_grad=True) for a in arrays]
    fn(*tensors).backward()
    analytic = [t.grad.data if t.grad is not None else np.zeros_like(t.data) for t in tensors]

    worst = 0.0
    for k, base in enumerate(arrays):
        it = np.nditer(base, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            numeric = _central_difference(fn, arrays, k, idx, h)
            a = analytic[k][idx]
            worst = max(worst, abs(a - numeric) / max(1.0, abs(a), abs(numeric)))
    return worst


def _central_difference(fn, arrays, k, idx, h) -> float:
    def value(offset):
        shifted = [a.copy() for a in arrays]
        shifted[k][idx] += offset
        with no_grad():
            return fn(*[Tensor(a) for a in shifted]).item()

    return (value(h) - value(-h)) / (2 * h)
