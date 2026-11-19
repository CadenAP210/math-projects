"""A Cox-Ross-Rubinstein binomial tree: a fourth, independent reference for American prices.

Each step the stock moves up by u = e^{sigma sqrt(dt)} or down by 1/u, with risk-neutral
probability p = (e^{(r - q) dt} - 1/u) / (u - 1/u) of an up move. Rolling back, each node is
worth the larger of exercising now and the discounted expectation of its two children.
"""

from __future__ import annotations

import numpy as np


def crr(S, K, T, r, sigma, q=0.0, kind="put", american=True, steps=2000):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    p = (np.exp((r - q) * dt) - 1 / u) / (u - 1 / u)
    disc = np.exp(-r * dt)
    s = S * u ** (2 * np.arange(steps + 1) - steps)
    ex = (lambda x: np.maximum(x - K, 0.0)) if kind == "call" else (lambda x: np.maximum(K - x, 0.0))
    v = ex(s)
    for n in range(steps, 0, -1):
        s = s[1:] / u
        v = disc * (p * v[1:] + (1 - p) * v[:-1])
        if american:
            v = np.maximum(v, ex(s))
    return float(v[0])


def crr_converged(S, K, T, r, sigma, q=0.0, kind="put", american=True, steps=4000):
    """Average two adjacent step counts: CRR oscillates between odd and even trees."""
    return 0.5 * (crr(S, K, T, r, sigma, q, kind, american, steps) + crr(S, K, T, r, sigma, q, kind, american, steps + 1))
