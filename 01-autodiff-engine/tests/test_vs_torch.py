"""Cross-check against PyTorch in float64. Torch is only used here, never inside the engine."""

import numpy as np
import pytest

from autodiff import Tensor, grad
from autodiff.nn import cross_entropy

torch = pytest.importorskip("torch")
F = torch.nn.functional

rng = np.random.default_rng(3)


def test_mlp_gradients_match_torch():
    x = rng.normal(size=(32, 10))
    y = rng.integers(0, 4, size=32)
    weights = [rng.normal(size=(10, 16)), rng.normal(size=16), rng.normal(size=(16, 4)), rng.normal(size=4)]

    ours = [Tensor(w, requires_grad=True) for w in weights]
    w1, b1, w2, b2 = ours
    h = (Tensor(x) @ w1 + b1).tanh()
    cross_entropy((h @ w2 + b2).relu() + h.exp().mean(), y).backward()

    theirs = [torch.tensor(w, requires_grad=True) for w in weights]
    t1, c1, t2, c2 = theirs
    th = torch.tanh(torch.tensor(x) @ t1 + c1)
    F.cross_entropy(torch.relu(th @ t2 + c2) + th.exp().mean(), torch.tensor(y)).backward()

    for o, t in zip(ours, theirs):
        np.testing.assert_allclose(o.grad.data, t.grad.numpy(), rtol=0, atol=1e-10)


def test_hessian_vector_product_matches_torch():
    w0 = rng.normal(size=(5, 3))
    x = rng.normal(size=(8, 5))
    v = rng.normal(size=(5, 3))

    w = Tensor(w0, requires_grad=True)
    (g,) = grad((Tensor(x) @ w).tanh().exp().sum(), [w], create_graph=True)
    (hv,) = grad((g * Tensor(v)).sum(), [w])

    tw = torch.tensor(w0, requires_grad=True)
    (tg,) = torch.autograd.grad(torch.tanh(torch.tensor(x) @ tw).exp().sum(), tw, create_graph=True)
    (thv,) = torch.autograd.grad((tg * torch.tensor(v)).sum(), tw)

    np.testing.assert_allclose(hv.data, thv.numpy(), rtol=0, atol=1e-10)
