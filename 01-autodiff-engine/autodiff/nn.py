"""Layers and losses built on the Tensor engine."""

from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np

from autodiff.tensor import Tensor


class Module:
    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for value in vars(self).values():
            params.extend(_collect(value))
        return params

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class Linear(Module):
    def __init__(self, fan_in: int, fan_out: int, rng: np.random.Generator | None = None, dtype=np.float64):
        rng = rng or np.random.default_rng()
        # He initialization keeps activation variance steady through ReLU layers.
        std = np.sqrt(2.0 / fan_in)
        self.weight = Tensor(rng.normal(0.0, std, size=(fan_in, fan_out)).astype(dtype), requires_grad=True)
        self.bias = Tensor(np.zeros(fan_out, dtype=dtype), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Sequential(Module):
    def __init__(self, *layers: Module):
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MLP(Sequential):
    """Linear layers with ReLU between them; the output layer stays linear (logits)."""

    def __init__(self, sizes: Sequence[int], rng: np.random.Generator | None = None, dtype=np.float64):
        rng = rng or np.random.default_rng()
        layers: list[Module] = []
        for i, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(Linear(fan_in, fan_out, rng=rng, dtype=dtype))
            if i < len(sizes) - 2:
                layers.append(ReLU())
        super().__init__(*layers)


def log_softmax(logits: Tensor, axis: int = -1) -> Tensor:
    # Subtracting the row max is exact (softmax is shift-invariant) and prevents exp overflow.
    # It is a constant, so it contributes nothing to the gradient.
    shifted = logits - Tensor(logits.data.max(axis=axis, keepdims=True))
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def cross_entropy(logits: Tensor, targets: np.ndarray) -> Tensor:
    """Mean negative log-likelihood of integer class ``targets`` under softmax(logits)."""
    targets = np.asarray(targets)
    one_hot = np.zeros(logits.shape, dtype=logits.data.dtype)
    one_hot[np.arange(len(targets)), targets] = 1.0
    return -(log_softmax(logits) * Tensor(one_hot)).sum(axis=1).mean()


def _collect(value) -> Iterator[Tensor]:
    if isinstance(value, Tensor) and value.requires_grad:
        yield value
    elif isinstance(value, Module):
        yield from value.parameters()
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _collect(item)
