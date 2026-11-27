import numpy as np
import pytest
from scipy.optimize import linprog

from folio import blacklitterman as BL
from folio import cvar, risk, riskparity
from folio import frontier as F


def _cov(n=10, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return A @ A.T / n + np.diag(rng.uniform(0.01, 1, n))


def test_risk_parity_equalises_contributions():
    S = _cov()
    w, it = riskparity.erc(S)
    rc = F.risk_contributions(w, S)
    np.testing.assert_allclose(rc, np.full(10, 0.1), atol=1e-10)
    assert w.min() > 0 and it < 30


def test_risk_parity_two_assets_is_inverse_volatility():
    for rho in [-0.5, 0.0, 0.7]:
        S = np.array([[0.04, rho * 0.2 * 0.1], [rho * 0.2 * 0.1, 0.01]])
        w, _ = riskparity.erc(S)
        assert w[0] / w[1] == pytest.approx(0.1 / 0.2, rel=1e-10)


def test_risk_budgets():
    S = _cov(5, 1)
    b = np.array([0.4, 0.3, 0.1, 0.1, 0.1])
    w, _ = riskparity.erc(S, b)
    np.testing.assert_allclose(F.risk_contributions(w, S), b, atol=1e-10)


def test_black_litterman_without_views_returns_the_benchmark():
    S = _cov()
    wb = np.random.default_rng(1).dirichlet(np.ones(10))
    p = BL.posterior(S, wb)
    np.testing.assert_allclose(p.weights, wb, atol=1e-12)


def test_black_litterman_covariance_form_equals_precision_form():
    S = _cov(6, 2)
    wb = np.full(6, 1 / 6)
    P = np.array([[1, -1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0.0]])
    q = np.array([0.03, 0.1])
    tau, delta = 0.05, 2.5
    p = BL.posterior(S, wb, P, q, confidence=[1, 2], delta=delta, tau=tau)
    pi = delta * S @ wb
    Om = np.diag(np.diag(P @ (tau * S) @ P.T) / np.array([1, 2]))
    prec = np.linalg.inv(tau * S) + P.T @ np.linalg.inv(Om) @ P
    mu = np.linalg.solve(prec, np.linalg.solve(tau * S, pi) + P.T @ np.linalg.solve(Om, q))
    np.testing.assert_allclose(p.mu, mu, rtol=1e-10)
    np.testing.assert_allclose(p.cov, S + np.linalg.inv(prec), rtol=1e-10)


def test_confident_view_is_nearly_met():
    S = _cov(4, 3)
    P = np.array([[1, -1, 0, 0.0]])
    p = BL.posterior(S, np.full(4, 0.25), P, [0.05], confidence=[1e8])
    assert P @ p.mu == pytest.approx([0.05], abs=1e-6)


def test_min_cvar_matches_highs_and_its_own_historical_cvar():
    rng = np.random.default_rng(4)
    scen = 0.01 * rng.standard_t(4, (300, 8)) + 0.0005
    res = cvar.min_cvar(scen, 0.95)
    assert res.status == "optimal"
    A, b, c, lo = cvar.standard_form(scen * 100, 0.95)
    h = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    assert res.cvar == pytest.approx((h.fun + lo) / 100, rel=1e-7)
    v, cv = risk.historical(scen @ res.w, 0.95)
    assert cv == pytest.approx(res.cvar, rel=1e-6)
    # no long-only portfolio does better
    for _ in range(200):
        w = rng.dirichlet(np.ones(8))
        assert risk.historical(scen @ w, 0.95)[1] >= res.cvar - 1e-9


def test_min_cvar_with_return_target():
    rng = np.random.default_rng(5)
    scen = 0.01 * rng.standard_normal((250, 6)) + np.linspace(0, 0.002, 6)
    mu = scen.mean(0)
    target = float(np.quantile(mu, 0.7))
    res = cvar.min_cvar(scen, 0.9, target, mu)
    assert mu @ res.w >= target - 1e-8
