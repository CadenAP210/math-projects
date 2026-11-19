import numpy as np
import pytest

from pricer import black_scholes as bs
from pricer.binomial import crr_converged
from pricer.pde import cell_average_payoff, psor, solve, thomas

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.01


def test_thomas_matches_a_dense_solve():
    rng = np.random.default_rng(0)
    n = 40
    lo, up = rng.normal(size=n), rng.normal(size=n)
    diag = np.abs(lo) + np.abs(up) + 1 + rng.random(n)
    rhs = rng.normal(size=n)
    dense = np.diag(diag) + np.diag(lo[1:], -1) + np.diag(up[:-1], 1)
    assert np.allclose(thomas(lo, diag, up, rhs), np.linalg.solve(dense, rhs))


def test_cell_average_is_the_exact_mean_of_the_payoff():
    s = np.array([100.0, 104.5, 105.0, 106.2, 130.0])
    ds = 1.7
    fine = ((np.arange(200_000) + 0.5) / 200_000 - 0.5)[:, None] * ds + s  # cell midpoints
    for kind in ("call", "put"):
        brute = (np.maximum(fine - K, 0) if kind == "call" else np.maximum(K - fine, 0)).mean(axis=0)
        assert np.allclose(cell_average_payoff(s, ds, K, kind), brute, atol=1e-8)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_matches_the_closed_form(kind):
    g = solve(S, K, T, R, SIG, Q, kind, nodes_to_spot=200)
    exact = bs.greeks(S, K, T, R, SIG, Q, kind)
    assert g.price == pytest.approx(bs.price(S, K, T, R, SIG, Q, kind), abs=1e-4)
    assert g.delta == pytest.approx(exact["delta"], abs=1e-4)
    assert g.gamma == pytest.approx(exact["gamma"], abs=1e-4)
    assert g.theta == pytest.approx(exact["theta"], rel=2e-3)


def test_second_order_convergence():
    exact = bs.price(S, K, T, R, SIG, Q, "put")
    errors = [abs(solve(S, K, T, R, SIG, Q, "put", nodes_to_spot=n).price - exact) for n in (50, 100, 200, 400)]
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all(np.abs(ratios - 4) < 0.5), ratios


def test_rannacher_start_removes_the_gamma_ringing_at_the_strike():
    exact = bs.greeks(K, K, 0.05, R, SIG, Q, "call")["gamma"]  # short expiry: the kink is still sharp
    plain = solve(K, K, 0.05, R, SIG, Q, "call", nodes_to_spot=200, steps=20, rannacher=False, smooth=False)
    damped = solve(K, K, 0.05, R, SIG, Q, "call", nodes_to_spot=200, steps=20, rannacher=True, smooth=False)
    assert abs(damped.gamma - exact) < 0.05 * exact
    assert abs(plain.gamma - exact) > 4 * abs(damped.gamma - exact)


def test_psor_solves_the_complementarity_problem():
    rng = np.random.default_rng(1)
    n = 30
    lo, up = -rng.random(n), -rng.random(n)
    diag = 2.5 + rng.random(n)
    rhs, floor = rng.normal(size=n), rng.normal(size=n)
    x, _ = psor(lo, diag, up, rhs, floor, np.zeros(n))
    a = np.diag(diag) + np.diag(lo[1:], -1) + np.diag(up[:-1], 1)
    slack = a @ x - rhs
    assert np.all(x >= floor - 1e-12) and np.all(slack >= -1e-8)
    assert np.allclose(slack * (x - floor), 0, atol=1e-8)


def test_american_put_matches_a_binomial_tree_and_exceeds_the_european():
    g = solve(S, K, T, R, SIG, Q, "put", american=True, nodes_to_spot=200)
    tree = crr_converged(S, K, T, R, SIG, Q, "put", american=True)
    assert g.price == pytest.approx(tree, abs=2e-3)
    assert g.price > bs.price(S, K, T, R, SIG, Q, "put") + 0.2
    assert 60 < g.boundary < K  # exercise early once the stock has fallen far enough


def test_american_call_without_dividends_is_never_exercised_early():
    euro = bs.price(S, K, T, R, SIG, 0.0, "call")
    amer = solve(S, K, T, R, SIG, 0.0, "call", american=True, nodes_to_spot=100).price
    assert amer == pytest.approx(euro, abs=2e-3)
