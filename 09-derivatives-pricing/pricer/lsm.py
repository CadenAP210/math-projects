"""Step 4: American options by Longstaff-Schwartz regression Monte Carlo.

Simulate paths, then walk back from expiry. At each exercise date, exercising pays the
intrinsic value; holding is worth the conditional expectation of the discounted future cash
flow given today's price. That expectation is estimated by least squares: regress the realised
discounted cash flows on a few functions of S, using only paths in the money, where the choice
matters. Exercise where intrinsic value beats the fitted continuation value.

The estimate is biased low: the fitted rule is a slightly worse than optimal stopping rule.
Fitting the rule on one set of paths and pricing on an independent set keeps the bias purely
low (no foresight from fitting to the same noise), so the PDE price should sit just above it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pricer.monte_carlo import gbm_paths


@dataclass
class LsmEstimate:
    price: float
    stderr: float
    european: float  # the same paths held to expiry, for the early-exercise premium


def _basis(x):
    """1, x, x^2, x^3 with x = S/K, centred near 1 so the regression is well conditioned."""
    return np.stack([np.ones_like(x), x, x * x, x * x * x], axis=1)


def american(S, K, T, r, sigma, q=0.0, kind="put", n=100_000, steps=50, rng=None, separate=True) -> LsmEstimate:
    rng = rng or np.random.default_rng()
    exercise = (lambda s: np.maximum(K - s, 0.0)) if kind == "put" else (lambda s: np.maximum(s - K, 0.0))
    dt = T / steps
    disc = np.exp(-r * dt)

    def fit(paths):
        """Regression coefficients per exercise date, walking back from expiry."""
        cash = exercise(paths[:, -1])
        coefs = [None] * steps
        for t in range(steps - 1, 0, -1):
            cash = cash * disc
            s = paths[:, t]
            itm = exercise(s) > 0
            if itm.sum() < 10:
                continue
            beta, *_ = np.linalg.lstsq(_basis(s[itm] / K), cash[itm], rcond=None)
            coefs[t] = beta
            ex_now = itm.copy()
            ex_now[itm] = exercise(s[itm]) > _basis(s[itm] / K) @ beta
            cash = np.where(ex_now, exercise(s), cash)
        return coefs

    def price_with(paths, coefs):
        """Each path's discounted cash flow under the fitted rule: the first date it says exercise."""
        value = exercise(paths[:, -1]) * np.exp(-r * T)
        alive = np.ones(len(paths), dtype=bool)
        for t in range(1, steps):
            beta = coefs[t]
            if beta is None:
                continue
            s = paths[:, t]
            intrinsic = exercise(s)
            stop = alive & (intrinsic > 0) & (intrinsic > _basis(s / K) @ beta)
            value[stop] = intrinsic[stop] * np.exp(-r * t * dt)
            alive &= ~stop
        return value

    train = gbm_paths(S, T, r, sigma, q, steps, n, rng, antithetic=True)
    coefs = fit(train)
    test = gbm_paths(S, T, r, sigma, q, steps, n, rng, antithetic=True) if separate else train
    values = price_with(test, coefs)
    half = n // 2  # antithetic: average each pair so the samples are independent
    pairs = 0.5 * (values[:half] + values[half:])
    euro = np.exp(-r * T) * exercise(test[:, -1])
    # Exercising today is also allowed. Its value is known exactly, so it carries no error.
    now = float(exercise(np.array([S]))[0])
    if now >= pairs.mean():
        return LsmEstimate(now, 0.0, float(euro.mean()))
    return LsmEstimate(float(pairs.mean()), float(pairs.std(ddof=1) / np.sqrt(half)), float(euro.mean()))
