import numpy as np
import pytest

from pricer.black_scholes import greeks, implied_vol, price

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.04, 0.25, 0.01


def test_textbook_value():
    # Hull, Options, Futures and Other Derivatives, example 15.6: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert price(42, 40, 0.5, 0.10, 0.20, kind="call") == pytest.approx(4.76, abs=5e-3)
    assert price(42, 40, 0.5, 0.10, 0.20, kind="put") == pytest.approx(0.81, abs=5e-3)


def test_put_call_parity():
    c = price(S, K, T, R, SIG, Q, "call")
    p = price(S, K, T, R, SIG, Q, "put")
    assert c - p == pytest.approx(S * np.exp(-Q * T) - K * np.exp(-R * T), abs=1e-12)


def test_limits():
    # Zero volatility: the discounted intrinsic value of the forward.
    fwd_intrinsic = max(S * np.exp(-Q * T) - K * np.exp(-R * T), 0)
    assert price(S, K, T, R, 1e-9, Q, "call") == pytest.approx(fwd_intrinsic, abs=1e-9)
    # Huge volatility: a call is worth the (dividend-discounted) stock.
    assert price(S, K, T, R, 50.0, Q, "call") == pytest.approx(S * np.exp(-Q * T), rel=1e-6)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = greeks(S, K, T, R, SIG, Q, kind)
    f = lambda **kw: price(**{"S": S, "K": K, "T": T, "r": R, "sigma": SIG, "q": Q, "kind": kind, **kw})
    h = 1e-4
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((f(S=S + 1e-2) - 2 * f() + f(S=S - 1e-2)) / 1e-4, rel=1e-5)
    assert g["vega"] == pytest.approx((f(sigma=SIG + h) - f(sigma=SIG - h)) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((f(r=R + h) - f(r=R - h)) / (2 * h), rel=1e-6)
    # Theta is the derivative with respect to calendar time: minus d/dT.
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), rel=1e-6)


def test_greeks_satisfy_the_black_scholes_pde():
    # theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma - r V = 0, for any European payoff.
    for kind in ("call", "put"):
        g = greeks(S, K, T, R, SIG, Q, kind)
        v = price(S, K, T, R, SIG, Q, kind)
        residual = g["theta"] + (R - Q) * S * g["delta"] + 0.5 * SIG**2 * S**2 * g["gamma"] - R * v
        assert residual == pytest.approx(0, abs=1e-10)


def test_implied_vol_round_trip_over_a_grid():
    recovered = 0
    for k in (60, 90, 100, 110, 160):
        for t in (0.02, 0.5, 3.0):
            for sig in (0.05, 0.3, 1.2):
                for kind in ("call", "put"):
                    p = price(S, k, t, R, sig, Q, kind)
                    iv = implied_vol(p, S, k, t, R, Q, kind)
                    vega = greeks(S, k, t, R, sig, Q, kind)["vega"]
                    # Deep in or out of the money, sigma moves the price by less than rounding error:
                    # the price then sits on its no-arbitrage bound and carries no information about sigma.
                    if vega * sig < 1e-8 * max(p, 1.0):
                        continue
                    assert price(S, k, t, R, iv, Q, kind) == pytest.approx(p, rel=1e-10, abs=1e-12)
                    if vega > 1e-3:
                        assert iv == pytest.approx(sig, rel=1e-6)
                        recovered += 1
    assert recovered > 60


def test_implied_vol_rejects_prices_outside_the_no_arbitrage_bounds():
    assert np.isnan(implied_vol(0.5 * max(S - K, 0) + 200, S, K, T, R, Q, "call"))  # above the stock price
    assert np.isnan(implied_vol(1e-3, 150, 100, T, R, 0, "call"))  # below intrinsic


def test_vectorised():
    ks = np.array([80.0, 100.0, 120.0])
    out = price(S, ks, T, R, SIG, Q, "call")
    assert out.shape == (3,) and np.all(np.diff(out) < 0)
