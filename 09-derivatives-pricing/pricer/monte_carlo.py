"""Step 2: Monte Carlo pricing of European options, with two variance reductions.

Under the risk-neutral measure, ln S_T = ln S_0 + (r - q - sigma^2/2) T + sigma sqrt(T) Z with
Z ~ N(0, 1), and the price is e^{-rT} E[payoff(S_T)]. The sample mean of N discounted payoffs
is unbiased, with standard error s / sqrt(N): it shrinks as 1/sqrt(N) whatever the method, and
variance reduction lowers the constant s.

- Antithetic variates: use Z and -Z together and average the pair. For a payoff that is close to
  monotone in Z, the two are negatively correlated, so the pair's mean varies less.
- Control variate: the discounted terminal stock price X = e^{-rT} S_T has a known mean,
  S_0 e^{-qT}. Estimate Y - b (X - E[X]) with b = cov(Y, X) / var(X): unbiased for any fixed b,
  and with this b its variance is var(Y)(1 - rho^2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Estimate:
    price: float
    stderr: float
    n: int  # normal draws used


def payoff(s, K, kind):
    return np.maximum(s - K, 0.0) if kind == "call" else np.maximum(K - s, 0.0)


def terminal(S, T, r, sigma, q, z):
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def european(S, K, T, r, sigma, q=0.0, kind="call", n=100_000, method="both", rng=None) -> Estimate:
    """Price with n normal draws. method: "plain", "antithetic", "control" or "both"."""
    rng = rng or np.random.default_rng()
    disc = np.exp(-r * T)
    antithetic = method in ("antithetic", "both")
    z = rng.standard_normal(n // 2 if antithetic else n)
    if antithetic:
        s_up, s_dn = terminal(S, T, r, sigma, q, z), terminal(S, T, r, sigma, q, -z)
        y = disc * 0.5 * (payoff(s_up, K, kind) + payoff(s_dn, K, kind))
        x = disc * 0.5 * (s_up + s_dn)
    else:
        s = terminal(S, T, r, sigma, q, z)
        y = disc * payoff(s, K, kind)
        x = disc * s
    if method in ("control", "both"):
        b = np.cov(y, x)[0, 1] / np.var(x, ddof=1)
        y = y - b * (x - S * np.exp(-q * T))
    return Estimate(float(y.mean()), float(y.std(ddof=1) / np.sqrt(len(y))), n)


def gbm_paths(S, T, r, sigma, q=0.0, steps=50, n=10_000, rng=None, antithetic=False):
    """Risk-neutral paths on an even time grid, shape (n, steps + 1). Exact in distribution at every step."""
    rng = rng or np.random.default_rng()
    dt = T / steps
    z = rng.standard_normal((n // 2 if antithetic else n, steps))
    if antithetic:
        z = np.concatenate([z, -z])
    log_inc = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_s = np.concatenate([np.zeros((len(z), 1)), np.cumsum(log_inc, axis=1)], axis=1)
    return S * np.exp(log_s)
