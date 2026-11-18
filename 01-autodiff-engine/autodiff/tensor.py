"""Reverse-mode automatic differentiation on NumPy arrays.

Every backward rule below is written with Tensor operations rather than raw
NumPy. When backpropagation runs with ``create_graph=True`` those operations
record a new graph, so gradients are themselves differentiable. That one design
choice is what gives double backward and Hessian-vector products for free.
"""

from __future__ import annotations

import contextlib
from typing import Callable, Iterable, Sequence

import numpy as np

_grad_enabled = True


@contextlib.contextmanager
def no_grad():
    """Run operations without recording a graph."""
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, False
    try:
        yield
    finally:
        _grad_enabled = previous


@contextlib.contextmanager
def _grad_mode(enabled: bool):
    global _grad_enabled
    previous, _grad_enabled = _grad_enabled, enabled
    try:
        yield
    finally:
        _grad_enabled = previous


def _as_array(data, dtype=None) -> np.ndarray:
    if isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.floating) and dtype is None:
        return data
    return np.asarray(data, dtype=dtype or np.float64)


class Tensor:
    __array_priority__ = 100  # make `ndarray * Tensor` defer to Tensor.__rmul__

    def __init__(
        self,
        data,
        requires_grad: bool = False,
        _parents: tuple[Tensor, ...] = (),
        _backward: Callable[[Tensor], Sequence[Tensor | None]] | None = None,
        _op: str = "",
    ):
        self.data = _as_array(data)
        self.requires_grad = requires_grad
        self.grad: Tensor | None = None
        self._parents = _parents
        self._backward = _backward
        self._op = _op

    # ----- basic properties -------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def __repr__(self) -> str:
        grad = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data!r}{grad})"

    def detach(self) -> Tensor:
        return Tensor(self.data)

    def item(self) -> float:
        return float(self.data)

    # ----- graph construction -----------------------------------------------

    @staticmethod
    def _make(data, parents: tuple[Tensor, ...], backward, op: str) -> Tensor:
        if _grad_enabled and any(p.requires_grad for p in parents):
            return Tensor(data, requires_grad=True, _parents=parents, _backward=backward, _op=op)
        return Tensor(data)

    def _lift(self, other) -> Tensor:
        # Python scalars take this tensor's dtype so float32 models stay float32.
        return other if isinstance(other, Tensor) else Tensor(np.asarray(other, dtype=self.data.dtype))

    # ----- elementwise arithmetic -------------------------------------------

    def __add__(self, other) -> Tensor:
        other = self._lift(other)
        a, b = self, other
        return Tensor._make(
            a.data + b.data,
            (a, b),
            lambda g: (_unbroadcast(g, a.shape), _unbroadcast(g, b.shape)),
            "+",
        )

    def __mul__(self, other) -> Tensor:
        other = self._lift(other)
        a, b = self, other
        return Tensor._make(
            a.data * b.data,
            (a, b),
            lambda g: (_unbroadcast(g * b, a.shape), _unbroadcast(g * a, b.shape)),
            "*",
        )

    def __pow__(self, exponent: float) -> Tensor:
        if isinstance(exponent, Tensor):
            raise TypeError("only constant exponents are supported; use exp(b * log(a)) for a tensor exponent")
        a = self
        return Tensor._make(
            a.data**exponent,
            (a,),
            lambda g: (g * exponent * a ** (exponent - 1),),
            f"**{exponent}",
        )

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other) -> Tensor:
        return self + (-self._lift(other))

    def __truediv__(self, other) -> Tensor:
        return self * self._lift(other) ** -1

    def __radd__(self, other) -> Tensor:
        return self + other

    def __rmul__(self, other) -> Tensor:
        return self * other

    def __rsub__(self, other) -> Tensor:
        return self._lift(other) - self

    def __rtruediv__(self, other) -> Tensor:
        return self._lift(other) / self

    # ----- elementwise functions --------------------------------------------

    def exp(self) -> Tensor:
        a = self
        out = Tensor._make(np.exp(a.data), (a,), lambda g: (g * out,), "exp")
        return out

    def log(self) -> Tensor:
        a = self
        return Tensor._make(np.log(a.data), (a,), lambda g: (g / a,), "log")

    def tanh(self) -> Tensor:
        a = self
        out = Tensor._make(np.tanh(a.data), (a,), lambda g: (g * (1.0 - out * out),), "tanh")
        return out

    def relu(self) -> Tensor:
        a = self
        mask = Tensor((a.data > 0).astype(a.data.dtype))
        return Tensor._make(a.data * mask.data, (a,), lambda g: (g * mask,), "relu")

    # ----- linear algebra and shape -----------------------------------------

    def __matmul__(self, other) -> Tensor:
        other = self._lift(other)
        a, b = self, other
        if a.ndim < 2 or b.ndim < 2:
            raise ValueError("matmul needs at least 2D operands; reshape vectors to (n, 1) or (1, n)")
        # dA = dC·Bᵀ and dB = Aᵀ·dC, then undo any batch broadcasting.
        return Tensor._make(
            a.data @ b.data,
            (a, b),
            lambda g: (
                _unbroadcast(g @ b.transpose(_swap_last(b.ndim)), a.shape),
                _unbroadcast(a.transpose(_swap_last(a.ndim)) @ g, b.shape),
            ),
            "@",
        )

    def __rmatmul__(self, other) -> Tensor:
        return self._lift(other) @ self

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        a = self
        axes = _normalize_axes(axis, a.ndim)
        kept_shape = tuple(1 if i in axes else s for i, s in enumerate(a.shape))
        return Tensor._make(
            a.data.sum(axis=axes, keepdims=keepdims),
            (a,),
            lambda g: (g.reshape(*kept_shape).broadcast_to(a.shape),),
            "sum",
        )

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        axes = _normalize_axes(axis, self.ndim)
        count = int(np.prod([self.shape[i] for i in axes])) if axes else 1
        return self.sum(axis=axis, keepdims=keepdims) * (1.0 / count)

    def reshape(self, *shape) -> Tensor:
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        a = self
        return Tensor._make(a.data.reshape(shape), (a,), lambda g: (g.reshape(*a.shape),), "reshape")

    def transpose(self, axes: Sequence[int] | None = None) -> Tensor:
        a = self
        axes = tuple(reversed(range(a.ndim))) if axes is None else tuple(axes)
        inverse = tuple(np.argsort(axes))
        return Tensor._make(a.data.transpose(axes), (a,), lambda g: (g.transpose(inverse),), "transpose")

    def broadcast_to(self, shape: tuple[int, ...]) -> Tensor:
        a = self
        if a.shape == tuple(shape):
            return a
        return Tensor._make(
            np.broadcast_to(a.data, shape).copy(),
            (a,),
            lambda g: (_unbroadcast(g, a.shape),),
            "broadcast",
        )

    # ----- backpropagation --------------------------------------------------

    def backward(self, gradient: Tensor | np.ndarray | None = None, create_graph: bool = False) -> None:
        """Accumulate d(self)/d(leaf) into ``leaf.grad`` for every leaf that requires grad."""
        grads, order = _backprop(self, gradient, create_graph)
        with _grad_mode(create_graph):
            for node in order:
                if node._backward is None and node.requires_grad and id(node) in grads:
                    g = grads[id(node)]
                    node.grad = g if node.grad is None else node.grad + g


def grad(
    output: Tensor,
    inputs: Iterable[Tensor],
    gradient: Tensor | np.ndarray | None = None,
    create_graph: bool = False,
) -> list[Tensor]:
    """Return d(output)/d(input) for each input without touching ``.grad``.

    With ``create_graph=True`` the returned gradients carry their own graph and
    can be differentiated again.
    """
    inputs = list(inputs)
    grads, _ = _backprop(output, gradient, create_graph)
    return [grads.get(id(x), Tensor(np.zeros_like(x.data))) for x in inputs]


def _backprop(root: Tensor, gradient, create_graph: bool) -> tuple[dict[int, Tensor], list[Tensor]]:
    if not root.requires_grad:
        raise RuntimeError("backward called on a tensor that does not require grad")
    if gradient is None:
        if root.data.size != 1:
            raise RuntimeError("gradient must be given for non-scalar outputs")
        gradient = np.ones_like(root.data)
    seed = gradient if isinstance(gradient, Tensor) else Tensor(np.asarray(gradient, dtype=root.data.dtype))

    order = _topological_order(root)
    grads: dict[int, Tensor] = {id(root): seed}
    with _grad_mode(create_graph):
        for node in reversed(order):
            g = grads.get(id(node))
            if g is None or node._backward is None:
                continue
            for parent, pg in zip(node._parents, node._backward(g)):
                if pg is None or not parent.requires_grad:
                    continue
                key = id(parent)
                grads[key] = pg if key not in grads else grads[key] + pg
    return grads, order


def _topological_order(root: Tensor) -> list[Tensor]:
    # Iterative DFS: recursion would overflow on long chains such as RNN unrolls.
    order: list[Tensor] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        stack.append((node, True))
        for parent in node._parents:
            if id(parent) not in visited:
                stack.append((parent, False))
    return order


def _unbroadcast(g: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Sum ``g`` over the axes that broadcasting expanded, so it matches ``shape``."""
    if g.shape == tuple(shape):
        return g
    lead = g.ndim - len(shape)
    axes = tuple(range(lead)) + tuple(
        i + lead for i, size in enumerate(shape) if size == 1 and g.shape[i + lead] != 1
    )
    return g.sum(axis=axes).reshape(*shape)


def _normalize_axes(axis, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    if isinstance(axis, int):
        axis = (axis,)
    return tuple(a % ndim for a in axis)


def _swap_last(ndim: int) -> tuple[int, ...]:
    return tuple(range(ndim - 2)) + (ndim - 1, ndim - 2)
