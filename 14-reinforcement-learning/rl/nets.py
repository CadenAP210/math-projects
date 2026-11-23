"""Small tanh networks whose gradients come from project 01's reverse-mode autodiff engine.

Rollouts call ``numpy_forward`` (plain NumPy, no graph) because acting needs no gradient; updates call
``forward`` on Tensors and differentiate through it.
"""

from __future__ import annotations

import numpy as np

try:
    from autodiff import Tensor
    from autodiff.nn import log_softmax
    from autodiff.optim import Adam
except ImportError:  # running from this project's folder, next to project 01
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01-autodiff-engine"))
    from autodiff import Tensor
    from autodiff.nn import log_softmax
    from autodiff.optim import Adam

__all__ = ["Net", "Tensor", "log_softmax", "Adam", "softmax"]


class Net:
    def __init__(self, sizes: list[int], rng: np.random.Generator, out_scale: float = 1.0):
        self.layers = []
        for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            last = i == len(sizes) - 2
            # Orthogonal initialization; a small last layer makes the first policy close to uniform.
            gain = out_scale if last else np.sqrt(2.0)
            W = np.linalg.qr(rng.normal(size=(max(fan_in, fan_out), max(fan_in, fan_out))))[0][:fan_in, :fan_out]
            self.layers.append((Tensor(gain * W, requires_grad=True), Tensor(np.zeros(fan_out), requires_grad=True)))

    def parameters(self) -> list:
        return [p for layer in self.layers for p in layer]

    def forward(self, x) -> Tensor:
        h = x if isinstance(x, Tensor) else Tensor(np.asarray(x, float))
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = h.tanh()
        return h

    def numpy_forward(self, x: np.ndarray) -> np.ndarray:
        h = np.asarray(x, float)
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.data + b.data
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return h

    def get(self) -> list[list]:
        return [[W.data.tolist(), b.data.tolist()] for W, b in self.layers]

    def set(self, weights) -> None:
        for (W, b), (w, c) in zip(self.layers, weights):
            W.data[...] = np.asarray(w)
            b.data[...] = np.asarray(c)


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def one_hot(actions: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((len(actions), k))
    out[np.arange(len(actions)), actions] = 1.0
    return out
