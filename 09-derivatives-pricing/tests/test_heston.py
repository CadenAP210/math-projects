import numpy as np
import pytest
from scipy.integrate import quad

from pricer import black_scholes as bs
from pricer import heston as H

S, R, Q = 100.0, 0.03, 0.01
P = H.Params(v0=0.05, kappa=1.8, theta=0.06, xi=0.7, rho=-0.7)


def test_char_func_basics():
    for T in (0.1, 1.0, 5.0):
        assert H.char_func(0.0, T, P) == pytest.approx(1.0)
        # E[e^X] = E[S_T / F] = 1: the forward is fair.
        assert H.char_func(-1j, T, P) == pytest.approx(1.0, abs=1e-12)


def test_reduces_to_black_scholes_without_vol_of_vol():
    p = H.Params(v0=0.04, kappa=1.0, theta=0.04, xi=1e-4, rho=0.0)
    ks = np.array([70.0, 90.0, 100.0, 115.0, 140.0])
    for T in (0.05, 0.5, 2.0):
        assert np.allclose(H.call_price(S, ks, T, R, Q, p), bs.price(S, ks, T, R, 0.2, Q), atol=1e-6)


def test_quadrature_matches_adaptive_integration():
    T, K = 0.25, 92.0
    k = np.log(S / K) + (R - Q) * T

    def f(u):
        return np.real(np.exp(1j * u * k) * H.char_func(u - 0.5j, T, P)) / (u * u + 0.25)

    integral = quad(f, 0, np.inf, limit=500)[0]
    exact = S * np.exp(-Q * T) - np.sqrt(S * K) * np.exp(-(R + Q) * T / 2) / np.pi * integral
    assert H.call_price(S, K, T, R, Q, P)[0] == pytest.approx(exact, abs=1e-8)


def test_fourier_price_agrees_with_simulation():
    T = 1.0
    ks = np.array([80.0, 100.0, 120.0])
    st = H.simulate(S, T, R, Q, P, n=400_000, steps=250, rng=np.random.default_rng(0))
    payoff = np.exp(-R * T) * np.maximum(st[:, None] - ks, 0)
    mc, se = payoff.mean(axis=0), payoff.std(axis=0) / np.sqrt(len(st))
    exact = H.call_price(S, ks, T, R, Q, P)
    # Full-truncation Euler has a small bias at 250 steps on top of the sampling error.
    assert np.all(np.abs(mc - exact) < 4 * se + 0.03)


def test_negative_correlation_makes_a_downward_skew():
    vols = H.implied_vols(S, np.array([80.0, 100.0, 120.0]), 0.5, R, Q, P)
    assert vols[0] > vols[1] > vols[2]


def test_calibration_recovers_known_parameters_from_their_own_smile():
    truth = H.Params(v0=0.035, kappa=2.5, theta=0.05, xi=0.55, rho=-0.65)
    quotes = []
    for T in (0.1, 0.3, 0.6, 1.0, 2.0):
        ks = S * np.exp(np.linspace(-0.3, 0.2, 9) * np.sqrt(T))
        for k, v in zip(ks, H.implied_vols(S, ks, T, R, Q, truth)):
            quotes.append((T, float(k), float(v)))
    fit = H.calibrate(quotes, S, R, Q)
    assert fit.rmse_vol < 1e-5
    assert fit.params.array() == pytest.approx(truth.array(), rel=2e-2)


def test_real_chain_loads_and_calibrates():
    from pricer import market

    chain = market.load()
    assert chain.spot == pytest.approx(730.2) and len(chain.expiries) > 20
    for e in chain.expiries:
        assert 0.0 < e.r < 0.1 and e.forward > 0
        if e.T > 0.25:
            assert 0.0 < e.q < 0.03  # SPY's dividend yield
    fit = H.calibrate(chain.quotes(max_per_expiry=12, min_T=0.04), chain.spot)
    assert fit.rmse_vol < 0.01  # within one vol point on average
    assert fit.params.rho < -0.5  # equity skew: volatility rises as the price falls
