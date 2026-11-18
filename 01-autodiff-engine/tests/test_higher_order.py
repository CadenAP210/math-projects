import numpy as np

from autodiff import Tensor, grad
from autodiff.hessian import hvp, top_hessian_eigenvalue

rng = np.random.default_rng(1)


def test_double_backward_of_cubic():
    x = Tensor(np.array([1.5, -2.0]), requires_grad=True)
    (g,) = grad((x**3).sum(), [x], create_graph=True)  # 3x²
    (h,) = grad(g.sum(), [x])  # 6x
    np.testing.assert_allclose(h.data, 6 * x.data)


def test_hvp_of_quadratic_form_equals_matrix_times_vector():
    # f(x) = ½ xᵀAx with A symmetric, so the Hessian is exactly A.
    m = rng.normal(size=(5, 5))
    a = Tensor(m + m.T)
    x = Tensor(rng.normal(size=(5, 1)), requires_grad=True)
    v = rng.normal(size=(5, 1))

    def loss():
        return 0.5 * (x.T @ a @ x).sum()

    (hv,) = hvp(loss, [x], [v])
    np.testing.assert_allclose(hv, (m + m.T) @ v, rtol=1e-12)


def test_hvp_matches_finite_difference_of_gradient():
    w = Tensor(rng.normal(size=(4, 3)), requires_grad=True)
    x = rng.normal(size=(6, 4))
    v = rng.normal(size=(4, 3))

    def loss():
        return (Tensor(x) @ w).tanh().sum() ** 2

    (hv,) = hvp(loss, [w], [v])

    def grad_at(wd):
        wt = Tensor(wd, requires_grad=True)
        ((Tensor(x) @ wt).tanh().sum() ** 2).backward()
        return wt.grad.data

    h = 1e-5
    fd = (grad_at(w.data + h * v) - grad_at(w.data - h * v)) / (2 * h)
    np.testing.assert_allclose(hv, fd, rtol=1e-6, atol=1e-8)


def test_power_iteration_finds_largest_eigenvalue():
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    eigs = np.array([9.0, 4.0, 2.0, 1.0, 0.5, -0.5])
    a = Tensor(q @ np.diag(eigs) @ q.T)
    x = Tensor(rng.normal(size=(6, 1)), requires_grad=True)

    def loss():
        return 0.5 * (x.T @ a @ x).sum()

    lam = top_hessian_eigenvalue(loss, [x], iters=200, seed=0)
    assert abs(lam - 9.0) < 1e-6
