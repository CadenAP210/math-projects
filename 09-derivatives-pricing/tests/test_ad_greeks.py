import numpy as np
import pytest

from pricer import black_scholes as bs
from pricer.ad_greeks import GREEKS, finite_difference, likelihood_ratio_gamma, pathwise

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.01


@pytest.mark.parametrize("kind", ["call", "put"])
def test_pathwise_autodiff_greeks_match_the_closed_form(kind):
    out = pathwise(S, K, T, R, SIG, Q, kind, n=200_000, rng=np.random.default_rng(0))
    exact = bs.greeks(S, K, T, R, SIG, Q, kind)
    assert abs(out["price"]["value"] - bs.price(S, K, T, R, SIG, Q, kind)) < 4 * out["price"]["stderr"]
    for name in GREEKS:
        assert abs(out[name]["value"] - exact[name]) < 4 * out[name]["stderr"], name


def test_autodiff_agrees_with_hand_derived_pathwise_delta():
    z = np.random.default_rng(1).standard_normal(50_000)
    st = S * np.exp((R - Q - SIG**2 / 2) * T + SIG * np.sqrt(T) * z)
    by_hand = np.exp(-R * T) * (st > K) * st / S
    out = pathwise(S, K, T, R, SIG, Q, "call", z=z)
    assert out["delta"]["value"] == pytest.approx(by_hand.mean(), rel=1e-12)


def test_pathwise_gamma_is_exactly_zero_and_likelihood_ratio_fixes_it():
    out = pathwise(S, K, T, R, SIG, Q, "call", n=20_000, rng=np.random.default_rng(2))
    assert out["gamma_pathwise"]["value"] == 0.0
    lr = likelihood_ratio_gamma(S, K, T, R, SIG, Q, "call", n=400_000, rng=np.random.default_rng(3))
    assert abs(lr["value"] - bs.greeks(S, K, T, R, SIG, Q, "call")["gamma"]) < 4 * lr["stderr"]


def test_finite_differences_need_common_random_numbers():
    rng = np.random.default_rng(4)
    crn = finite_difference(S, K, T, R, SIG, Q, n=100_000, rng=rng, common=True)
    fresh = finite_difference(S, K, T, R, SIG, Q, n=100_000, rng=rng, common=False)
    ad = pathwise(S, K, T, R, SIG, Q, n=100_000, rng=np.random.default_rng(5))
    for name in GREEKS:
        assert fresh[name]["stderr"] > 10 * crn[name]["stderr"], name
        assert crn[name]["stderr"] == pytest.approx(ad[name]["stderr"], rel=0.15), name
