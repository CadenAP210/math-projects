import numpy as np
import pytest

from autodiff import Tensor, no_grad
from autodiff.gradcheck import gradcheck

rng = np.random.default_rng(0)


def rand(*shape, low=-1.0, high=1.0):
    return rng.uniform(low, high, size=shape)


# Each case: name, function of Tensors returning a scalar, input arrays.
OP_CASES = [
    ("add", lambda a, b: (a + b).sum(), [rand(3, 4), rand(3, 4)]),
    ("sub", lambda a, b: (a - b).sum(), [rand(3, 4), rand(3, 4)]),
    ("mul", lambda a, b: (a * b).sum(), [rand(3, 4), rand(3, 4)]),
    ("div", lambda a, b: (a / b).sum(), [rand(3, 4), rand(3, 4, low=0.5, high=2.0)]),
    ("pow", lambda a: (a**3).sum(), [rand(3, 4)]),
    ("exp", lambda a: a.exp().sum(), [rand(3, 4)]),
    ("log", lambda a: a.log().sum(), [rand(3, 4, low=0.5, high=2.0)]),
    ("tanh", lambda a: a.tanh().sum(), [rand(3, 4)]),
    ("relu", lambda a: a.relu().sum(), [rand(3, 4)]),
    ("matmul", lambda a, b: (a @ b).sum(), [rand(3, 4), rand(4, 5)]),
    ("sum_axis", lambda a: (a.sum(axis=0) ** 2).sum(), [rand(3, 4)]),
    ("mean", lambda a: (a.mean(axis=1, keepdims=True) * a).sum(), [rand(3, 4)]),
    ("reshape", lambda a: (a.reshape(6, 2) ** 2).sum(), [rand(3, 4)]),
    ("transpose", lambda a, b: (a.T @ b).sum(), [rand(4, 3), rand(4, 2)]),
    ("broadcast_bias", lambda x, b: ((x + b) ** 2).sum(), [rand(8, 5), rand(5)]),
    ("broadcast_col", lambda x, b: (x * b).tanh().sum(), [rand(8, 5), rand(8, 1)]),
    ("composite", lambda a, b: ((a @ b).tanh() * (a @ b).exp()).mean(), [rand(3, 4), rand(4, 2)]),
]


@pytest.mark.parametrize("name,fn,inputs", OP_CASES, ids=[c[0] for c in OP_CASES])
def test_gradcheck(name, fn, inputs):
    if name == "relu":
        # Keep inputs away from the kink, where the derivative is undefined.
        inputs = [np.where(np.abs(x) < 0.05, 0.5, x) for x in inputs]
    assert gradcheck(fn, inputs) < 1e-6


def test_broadcast_bias_gradient_is_summed_over_batch():
    x = Tensor(rand(8, 5), requires_grad=True)
    b = Tensor(np.zeros(5), requires_grad=True)
    (x + b).sum().backward()
    assert b.grad.shape == (5,)
    np.testing.assert_allclose(b.grad.data, np.full(5, 8.0))


def test_reused_node_accumulates_gradient():
    x = Tensor(np.array([2.0]), requires_grad=True)
    y = x * x + x  # dy/dx = 2x + 1
    y.sum().backward()
    np.testing.assert_allclose(x.grad.data, [5.0])


def test_no_grad_builds_no_graph():
    x = Tensor(rand(3), requires_grad=True)
    with no_grad():
        y = (x * 2).exp()
    assert not y.requires_grad
    assert y._parents == ()


def test_scalar_operands_keep_float32():
    x = Tensor(np.ones(3, dtype=np.float32), requires_grad=True)
    y = 2.0 * x + 1.0
    assert y.data.dtype == np.float32


def test_deep_chain_does_not_hit_recursion_limit():
    x = Tensor(np.array([1.0]), requires_grad=True)
    y = x
    for _ in range(5000):
        y = y * 1.0
    y.sum().backward()
    np.testing.assert_allclose(x.grad.data, [1.0])
