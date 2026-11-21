import numpy as np
import pytest

from hmc import credit, targets

ALL = [targets.correlated_2d(), targets.scaled_gaussian(20), targets.banana(), targets.funnel(), targets.funnel(2)]


@pytest.mark.parametrize("t", ALL, ids=lambda t: t.name)
def test_gradient_matches_finite_differences(t):
    rng = np.random.default_rng(0)
    for q in t.exact(5, rng):
        U, g = t.potential_and_grad(q)
        h = 1e-6
        num = np.array([(t.potential(q + h * e) - t.potential(q - h * e)) / (2 * h) for e in np.eye(t.dim)])
        np.testing.assert_allclose(g, num, rtol=1e-5, atol=1e-5 * max(1.0, np.abs(g).max()))


@pytest.mark.parametrize("t", ALL[:4], ids=lambda t: t.name)
def test_potential_is_the_negative_log_density_of_the_exact_sampler(t):
    # If U is −log π up to a constant, then under π: E[∇U] = 0 and E[∇U·qᵀ] = I (Stein's identity, by
    # integration by parts). Checked within five standard errors.
    q = t.exact(40_000, np.random.default_rng(1))
    G = np.array([t.potential_and_grad(x)[1] for x in q])
    se = G.std(0) / np.sqrt(len(q))
    assert np.all(np.abs(G.mean(0)) < 5 * se)
    prod = G[:, :, None] * q[:, None, :]
    assert np.all(np.abs(prod.mean(0) - np.eye(t.dim)) < 5 * prod.std(0) / np.sqrt(len(q)) + 1e-12)


def test_funnel_neck_and_mouth():
    q = targets.funnel().exact(100_000, np.random.default_rng(2))
    assert q[:, 0].std() == pytest.approx(3.0, rel=0.02)
    neck = q[q[:, 0] < -5, 1]
    assert neck.std() < 0.1


def test_noncentred_funnel_maps_back_to_the_funnel():
    z = np.random.default_rng(3).standard_normal((100_000, 10))
    q = targets.funnel_from_noncentered(z)
    exact = targets.funnel().exact(100_000, np.random.default_rng(4))
    np.testing.assert_allclose(np.quantile(q[:, :2], [0.1, 0.5, 0.9], axis=0),
                               np.quantile(exact[:, :2], [0.1, 0.5, 0.9], axis=0), atol=0.1)


def test_credit_data_has_the_published_shape():
    X, y, names = credit.load()
    assert X.shape == (1000, 49) and len(names) == 49
    assert y.sum() == 300  # 700 good, 300 bad
    assert np.all(X[:, 0] == 1)
    np.testing.assert_allclose(X[:, 1:8].std(0), 0.5)


def test_autodiff_gradient_equals_the_hand_derived_one():
    ta, tn = credit.target("autodiff"), credit.target("numpy")
    for beta in np.random.default_rng(5).normal(0, 1, (5, 49)):
        Ua, ga = ta.potential_and_grad(beta)
        Un, gn = tn.potential_and_grad(beta)
        assert Ua == pytest.approx(Un, rel=1e-12)
        np.testing.assert_allclose(ga, gn, rtol=1e-10, atol=1e-10)


def test_logistic_potential_is_stable_for_huge_coefficients():
    U, g = credit.target("autodiff").potential_and_grad(np.full(49, 400.0))
    assert np.isfinite(U) and np.all(np.isfinite(g))
