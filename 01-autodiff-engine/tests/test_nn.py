import numpy as np
import pytest

from autodiff import Tensor
from autodiff.gradcheck import gradcheck
from autodiff.nn import MLP, Linear, cross_entropy, log_softmax
from autodiff.optim import SGD, Adam

rng = np.random.default_rng(2)


def test_log_softmax_rows_exponentiate_to_one():
    logits = Tensor(rng.normal(size=(4, 7)) * 50)  # large values test stability
    p = np.exp(log_softmax(logits).data)
    np.testing.assert_allclose(p.sum(axis=1), np.ones(4))


def test_cross_entropy_gradcheck():
    y = rng.integers(0, 5, size=6)
    assert gradcheck(lambda z: cross_entropy(z, y), [rng.normal(size=(6, 5))]) < 1e-6


def test_linear_layer_gradcheck():
    x = rng.normal(size=(8, 4))
    y = rng.integers(0, 3, size=8)
    layer = Linear(4, 3, rng=rng)

    def fn(w, b):
        layer.weight, layer.bias = w, b
        return cross_entropy(layer(Tensor(x)), y)

    assert gradcheck(fn, [layer.weight.data.copy(), layer.bias.data.copy()]) < 1e-6


@pytest.mark.parametrize("opt_cls,kwargs", [(SGD, {"lr": 0.5, "momentum": 0.9}), (Adam, {"lr": 0.05})])
def test_optimizers_fit_separable_data(opt_cls, kwargs):
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    model = MLP([2, 16, 2], rng=rng)
    opt = opt_cls(model.parameters(), **kwargs)
    for _ in range(200):
        loss = cross_entropy(model(Tensor(x)), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (model(Tensor(x)).data.argmax(axis=1) == y).mean()
    assert acc > 0.97
