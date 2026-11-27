import numpy as np
import pytest
from scipy.optimize import minimize

from folio import frontier as F
from folio import qp


def _problem(n=12, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    S = A @ A.T / n + 0.05 * np.eye(n)
    mu = rng.uniform(-0.05, 0.2, n)
    return S, mu


def _kkt_ok(S, mu, res, target, lb):
    w = res.x
    n = len(w)
    assert abs(w.sum() - 1) < 1e-10
    assert w.min() > lb - 1e-10
    if target is not None:
        assert mu @ w >= target - 1e-10
    # stacked constraints: [budget | target? | bounds]; inequality multipliers ≥ 0 and complementary
    me = 1
    ineq = res.multipliers[me:]
    assert ineq.min() > -1e-9
    cols = ([mu] if target is not None else []) + [np.eye(n)[i] for i in range(n)]
    rhs = ([target] if target is not None else []) + [lb] * n
    for u, c, b in zip(ineq, cols, rhs):
        assert abs(u * (c @ w - b)) < 1e-9
    # stationarity: 2Sw = u_budget·1 + Σ u_j c_j
    g = 2 * S @ w - res.multipliers[0] * np.ones(n) - sum(u * c for u, c in zip(ineq, cols))
    assert np.abs(g).max() < 1e-9


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("target", [None, 0.08, 0.15])
def test_long_only_matches_slsqp_and_satisfies_kkt(seed, target):
    S, mu = _problem(seed=seed)
    if target is not None and target > mu.max():
        pytest.skip("infeasible target")
    res = qp.portfolio(S, mu, target)
    assert res.status == "optimal"
    _kkt_ok(S, mu, res, target, 0.0)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if target is not None:
        cons.append({"type": "ineq", "fun": lambda w: mu @ w - target})
    ref = minimize(lambda w: w @ S @ w, np.ones(len(mu)) / len(mu), jac=lambda w: 2 * S @ w,
                   bounds=[(0, None)] * len(mu), constraints=cons, method="SLSQP", options={"ftol": 1e-15, "maxiter": 500})
    assert res.objective <= ref.fun + 1e-10


def test_unconstrained_case_is_closed_form_gmv():
    S, mu = _problem(20, 3)
    res = qp.portfolio(S, lb=-np.inf)
    np.testing.assert_allclose(res.x, F.gmv(S), atol=1e-12)


def test_equality_target_matches_lagrange_frontier():
    S, mu = _problem(15, 4)
    f = F.frontier(S, mu)
    r = 0.3  # above the GMV return, so μᵀw ≥ r binds
    res = qp.portfolio(S, mu, r, lb=-np.inf)
    np.testing.assert_allclose(res.x, f.weights(r), atol=1e-11)
    # the QP's multiplier on the return target is the frontier's 2λ (objective wᵀΣw, not ½wᵀΣw)
    assert res.multipliers[1] == pytest.approx(2 * f.multipliers(r)[0], rel=1e-9)


def test_infeasible_target_is_reported():
    S, mu = _problem(10, 1)
    assert qp.portfolio(S, mu, mu.max() + 0.01).status == "infeasible"


def test_duplicate_assets_degenerate_bounds():
    S, mu = _problem(6, 2)
    # two identical assets make the bound normals and the budget nearly dependent at the solution
    S2 = np.block([[S, S[:, :1]], [S[:1, :], S[:1, :1]]]) + 1e-9 * np.eye(7)
    res = qp.portfolio(S2, np.r_[mu, mu[0]], None, lb=0.0, ub=0.3)
    assert res.status == "optimal"
    assert res.x.max() <= 0.3 + 1e-10 and abs(res.x.sum() - 1) < 1e-10


def test_box_constraints():
    S, mu = _problem(10, 7)
    res = qp.portfolio(S, lb=-0.1, ub=0.2)
    assert res.x.min() >= -0.1 - 1e-12 and res.x.max() <= 0.2 + 1e-12
    ref = minimize(lambda w: w @ S @ w, np.ones(10) / 10, bounds=[(-0.1, 0.2)] * 10,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], method="SLSQP", options={"ftol": 1e-15})
    assert res.objective <= ref.fun + 1e-10
