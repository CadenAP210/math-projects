"""Step 1: Black-Scholes in closed form.

The stock follows geometric Brownian motion, dS = mu S dt + sigma S dW. For an option worth
V(S, t), Ito's lemma gives
    dV = (V_t + mu S V_S + 1/2 sigma^2 S^2 V_SS) dt + sigma S V_S dW.
Hold the option and short Delta = V_S shares: the dW terms cancel, so the portfolio is riskless
and must earn the risk-free rate r. With a continuous dividend yield q that gives the PDE
    V_t + (r - q) S V_S + 1/2 sigma^2 S^2 V_SS - r V = 0,
in which mu has disappeared. Its solution for a European payoff is the discounted expectation
of the payoff under the risk-neutral measure, where S drifts at r - q. For a call:
    C = S e^{-qT} N(d1) - K e^{-rT} N(d2),
    d1 = (ln(S/K) + (r - q + sigma^2/2) T) / (sigma sqrt T),  d2 = d1 - sigma sqrt T.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2 * np.pi)


def _pdf(x):
    return np.exp(-0.5 * x * x) / SQRT_2PI


def _d1_d2(S, K, T, r, sigma, q):
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol
    return d1, d1 - vol


def price(S, K, T, r, sigma, q=0.0, kind="call"):
    """European call or put price; broadcasts over array arguments."""
    S, K, T, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, sigma))
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    if kind == "call":
        out = S * df_q * ndtr(d1) - K * df_r * ndtr(d2)
    else:
        out = K * df_r * ndtr(-d2) - S * df_q * ndtr(-d1)
    return out[()] if out.ndim == 0 else out


def greeks(S, K, T, r, sigma, q=0.0, kind="call"):
    """Delta, gamma, vega (per unit sigma), theta (per year of calendar time) and rho (per unit r)."""
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    sqrt_t = np.sqrt(T)
    gamma = df_q * _pdf(d1) / (S * sigma * sqrt_t)
    vega = S * df_q * _pdf(d1) * sqrt_t
    decay = -S * df_q * _pdf(d1) * sigma / (2 * sqrt_t)
    if kind == "call":
        delta = df_q * ndtr(d1)
        theta = decay + q * S * df_q * ndtr(d1) - r * K * df_r * ndtr(d2)
        rho = K * T * df_r * ndtr(d2)
    else:
        delta = -df_q * ndtr(-d1)
        theta = decay - q * S * df_q * ndtr(-d1) + r * K * df_r * ndtr(-d2)
        rho = -K * T * df_r * ndtr(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(target, S, K, T, r, q=0.0, kind="call", tol=1e-12, max_iter=100):
    """The sigma at which the model price equals target, or nan if no sigma can.

    Price is strictly increasing in sigma, from the discounted forward intrinsic value (sigma -> 0)
    up to S e^{-qT} for a call (K e^{-rT} for a put). Newton's method on vega converges fast but can
    overshoot where vega is tiny, so every Newton step is kept inside a bracket that bisection
    shrinks: the method can't diverge.
    """
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    lower = max(S * df_q - K * df_r, 0.0) if kind == "call" else max(K * df_r - S * df_q, 0.0)
    upper = S * df_q if kind == "call" else K * df_r
    if not (lower < target < upper):
        return float("nan")
    lo, hi = 1e-6, 10.0
    sigma = 0.3
    for _ in range(max_iter):
        diff = float(price(S, K, T, r, sigma, q, kind)) - target
        if abs(diff) < tol * max(1.0, target):
            return sigma
        if diff > 0:
            hi = sigma
        else:
            lo = sigma
        vega = float(greeks(S, K, T, r, sigma, q, kind)["vega"])
        step = sigma - diff / vega if vega > 1e-300 else -1.0
        sigma = step if lo < step < hi else 0.5 * (lo + hi)
    return sigma
