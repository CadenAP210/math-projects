import numpy as np
import pytest
from sklearn.covariance import LedoitWolf

from folio import covariance as C


def _data(T=120, p=20, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((p, p))
    Sigma = A @ A.T / p + np.diag(rng.uniform(0.5, 2, p))
    X = rng.multivariate_normal(np.zeros(p), Sigma, T)
    return X, Sigma


def test_ledoit_wolf_matches_sklearn():
    X, _ = _data()
    e = C.ledoit_wolf(X)
    ref = LedoitWolf().fit(X)
    assert e.shrinkage == pytest.approx(ref.shrinkage_, rel=1e-12)
    np.testing.assert_allclose(e.cov, ref.covariance_, rtol=1e-12, atol=1e-15)


def _covcor(x):
    """Line-by-line port of Ledoit and Wolf's covCor.m, kept naive on purpose."""
    t, n = x.shape
    x = x - x.mean(0)
    sample = x.T @ x / t
    var = np.diag(sample)
    sv = np.sqrt(var)
    rbar = ((sample / np.outer(sv, sv)).sum() - n) / (n * (n - 1))
    prior = rbar * np.outer(sv, sv)
    np.fill_diagonal(prior, var)
    y = x**2
    phimat = y.T @ y / t - 2 * (x.T @ x) * sample / t + sample**2
    phi = phimat.sum()
    help_ = x.T @ x / t
    theta = (x**3).T @ x / t - np.diag(help_)[:, None] * sample - help_ * var[:, None] + var[:, None] * sample
    np.fill_diagonal(theta, 0)
    rho = np.diag(phimat).sum() + rbar * (np.outer(1 / sv, sv) * theta).sum()
    gamma = np.linalg.norm(sample - prior, "fro") ** 2
    d = max(0, min(1, (phi - rho) / gamma / t))
    return d * prior + (1 - d) * sample, d


def test_constant_correlation_matches_reference_port():
    X, _ = _data(T=90, p=15, seed=5)
    e = C.ledoit_wolf_cc(X)
    ref, d = _covcor(X)
    assert e.shrinkage == pytest.approx(d, rel=1e-12)
    np.testing.assert_allclose(e.cov, ref, rtol=1e-12)


def test_correlation_shrinkage_keeps_variances():
    X, _ = _data()
    X = X * np.linspace(0.1, 10, X.shape[1])
    e = C.ledoit_wolf_corr(X)
    np.testing.assert_allclose(np.diag(e.cov), X.var(0), rtol=1e-12)
    assert 0 < e.shrinkage < 1


def test_shrinkage_reduces_error_when_data_are_short():
    errs = {"sample": [], "lw": []}
    for seed in range(20):
        X, Sigma = _data(T=40, p=30, seed=seed)
        errs["sample"].append(np.linalg.norm(C.sample(X, ddof=0).cov - Sigma))
        errs["lw"].append(np.linalg.norm(C.ledoit_wolf(X).cov - Sigma))
    assert np.mean(errs["lw"]) < 0.8 * np.mean(errs["sample"])


def test_marchenko_pastur_density_and_edges():
    q = 0.3
    a, b = C.mp_edges(q)
    x = np.linspace(a, b, 200_001)
    mass = np.trapezoid(C.mp_density(x, q), x)
    assert mass == pytest.approx(1, abs=1e-3)
    rng = np.random.default_rng(0)
    p, T = 150, 500
    ev = np.linalg.eigvalsh(C.sample(rng.standard_normal((T, p))).cov)
    assert ev.min() > a * 0.9 and ev.max() < b * 1.1


def test_ewma_weights_recent_days():
    X = np.zeros((100, 2))
    X[-1] = [1, -1]
    e = C.ewma(X, 0.9)
    assert e.cov[0, 0] == pytest.approx(0.1 / (1 - 0.9**100))
    assert e.cov[0, 1] < 0
