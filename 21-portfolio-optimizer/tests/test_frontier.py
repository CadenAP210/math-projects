import numpy as np
import pytest

from folio import frontier as F


def _problem(n=8, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return A @ A.T / n + 0.1 * np.eye(n), rng.uniform(0, 0.15, n)


def test_frontier_weights_meet_constraints_and_variance_formula():
    S, mu = _problem()
    f = F.frontier(S, mu)
    for r in [-0.1, 0.0, 0.05, 0.4]:
        w = f.weights(r)
        assert w.sum() == pytest.approx(1)
        assert mu @ w == pytest.approx(r)
        assert w @ S @ w == pytest.approx(f.variance(r), rel=1e-12)


def test_multiplier_is_half_the_slope_of_variance():
    S, mu = _problem(seed=1)
    f = F.frontier(S, mu)
    r, h = 0.12, 1e-6
    slope = (f.variance(r + h) - f.variance(r - h)) / (2 * h)
    assert slope == pytest.approx(2 * f.multipliers(r)[0], rel=1e-6)


def test_gmv_is_vertex():
    S, mu = _problem(seed=2)
    f = F.frontier(S, mu)
    assert f.variance(f.gmv_return) == pytest.approx(1 / f.A)
    np.testing.assert_allclose(f.weights(f.gmv_return), f.gmv, atol=1e-12)


def test_tangency_has_the_best_sharpe_ratio():
    S, mu = _problem(seed=3)
    rf = 0.02
    f = F.frontier(S, mu)
    wt = f.tangency(rf)
    best = (mu @ wt - rf) / np.sqrt(wt @ S @ wt)
    assert best == pytest.approx(f.max_sharpe(rf), rel=1e-12)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        w = rng.standard_normal(len(mu))
        w /= w.sum()
        assert (mu @ w - rf) / np.sqrt(w @ S @ w) <= best + 1e-9


def test_risk_contributions_sum_to_one():
    S, _ = _problem(seed=4)
    rc = F.risk_contributions(np.ones(8) / 8, S)
    assert rc.sum() == pytest.approx(1)
