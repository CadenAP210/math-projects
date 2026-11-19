import numpy as np
import pytest

from pricer import black_scholes as bs
from pricer.lsm import american
from pricer.pde import solve

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.01


def test_longstaff_schwartz_sits_just_below_the_pde_price():
    pde = solve(S, K, T, R, SIG, Q, "put", american=True, nodes_to_spot=200).price
    est = american(S, K, T, R, SIG, Q, "put", n=200_000, steps=50, rng=np.random.default_rng(0))
    # Low bias from a slightly suboptimal rule and from exercising only at 50 dates.
    assert pde - 0.05 < est.price < pde + 3 * est.stderr


def test_early_exercise_premium_agrees_with_the_pde():
    pde_am = solve(S, K, T, R, SIG, Q, "put", american=True, nodes_to_spot=200).price
    pde_premium = pde_am - bs.price(S, K, T, R, SIG, Q, "put")
    est = american(S, K, T, R, SIG, Q, "put", n=200_000, steps=50, rng=np.random.default_rng(1))
    assert est.price - est.european == pytest.approx(pde_premium, abs=0.05)


def test_deep_in_the_money_put_is_exercised_immediately_in_effect():
    est = american(60, 100, 1.0, 0.08, 0.2, 0.0, "put", n=40_000, steps=50, rng=np.random.default_rng(2))
    assert est.price == pytest.approx(40.0, abs=0.05)
