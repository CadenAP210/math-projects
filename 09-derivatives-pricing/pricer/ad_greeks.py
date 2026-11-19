"""Stretch goal: pathwise Greeks by reverse-mode autodiff, using the engine from project 01.

The Monte Carlo price is a mean of discounted payoffs, each a smooth function of the inputs
along its path (except at the strike). Differentiating each path's payoff and averaging gives
an unbiased Greek whenever the payoff is continuous in the input. That is the pathwise method:
    delta = E[ e^{-rT} 1{S_T > K} S_T / S_0 ]  for a call.
Here the autodiff engine does the differentiating. Each path gets its own copy of S_0, sigma, r
and T as leaves, so a single backward pass returns every path's derivative, and with them each
Greek's standard error.

Gamma is where pathwise fails. The payoff's second derivative is zero except at the kink, where
it is a delta function that sampling never hits, so the pathwise gamma is exactly 0. Two fixes:
- likelihood ratio: differentiate the density of S_T, not the payoff. The weight
  (Z^2 - 1 - Z sigma sqrt T) / (S_0^2 sigma^2 T) multiplies the payoff itself, so nothing
  needs to be smooth;
- finite differences of the pathwise delta, with the same random numbers on both sides.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    from autodiff import Tensor, grad
except ImportError:  # run from this folder: use the sibling project's engine
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01-autodiff-engine"))
    from autodiff import Tensor, grad

from pricer.monte_carlo import terminal

GREEKS = ("delta", "vega", "rho", "theta")


def _summary(per_path):
    return {"value": float(per_path.mean()), "stderr": float(per_path.std(ddof=1) / np.sqrt(len(per_path)))}


def pathwise(S, K, T, r, sigma, q=0.0, kind="call", n=100_000, rng=None, z=None):
    """Price and first-order Greeks by autodiff through each simulated path.

    Returns {name: {"value", "stderr"}} for price, delta, vega, rho and theta, plus gamma as
    autodiff's second derivative, which comes out exactly 0 (see the module notes).
    """
    rng = rng or np.random.default_rng()
    z = rng.standard_normal(n) if z is None else z
    n = len(z)
    s0 = Tensor(np.full(n, float(S)), requires_grad=True)
    vol = Tensor(np.full(n, float(sigma)), requires_grad=True)
    rate = Tensor(np.full(n, float(r)), requires_grad=True)
    tau = Tensor(np.full(n, float(T)), requires_grad=True)
    st = s0 * ((rate - q - vol * vol * 0.5) * tau + vol * tau**0.5 * Tensor(z)).exp()
    payoff = (st - K).relu() if kind == "call" else (K - st).relu()
    value = (rate * tau * -1.0).exp() * payoff  # one discounted payoff per path
    # Seeding the backward pass with ones gives d(value_i)/d(leaf_i) for every path i at once.
    d_s, d_vol, d_rate, d_tau = grad(value, [s0, vol, rate, tau], gradient=np.ones(n), create_graph=True)
    d_ss = grad(d_s, [s0], gradient=np.ones(n))[0]
    out = {
        "price": _summary(value.data),
        "delta": _summary(d_s.data),
        "vega": _summary(d_vol.data),
        "rho": _summary(d_rate.data),
        "theta": _summary(-d_tau.data),  # calendar time runs against time to expiry
        "gamma_pathwise": _summary(d_ss.data),
    }
    return out


def likelihood_ratio_gamma(S, K, T, r, sigma, q=0.0, kind="call", n=100_000, rng=None, z=None):
    """Gamma as E[payoff x score weight]: the density of S_T is differentiated, not the payoff."""
    rng = rng or np.random.default_rng()
    z = rng.standard_normal(n) if z is None else z
    st = terminal(S, T, r, sigma, q, z)
    payoff = np.maximum(st - K, 0.0) if kind == "call" else np.maximum(K - st, 0.0)
    vol = sigma * np.sqrt(T)
    weight = (z * z - 1 - z * vol) / (S * S * vol * vol)
    return _summary(np.exp(-r * T) * payoff * weight)


def finite_difference(S, K, T, r, sigma, q=0.0, kind="call", n=100_000, rng=None, z=None, common=True, bump=1e-2):
    """Bump-and-reprice Greeks by central differences.

    common=True prices both bumped sides with the same normal draws: the noise cancels and the
    estimate tends to the pathwise one as the bump shrinks. common=False draws afresh for each side,
    so the two prices' independent noise is divided by the small bump.
    """
    rng = rng or np.random.default_rng()
    z = rng.standard_normal(n) if z is None else z
    base = {"S": S, "T": T, "r": r, "sigma": sigma}
    scales = {"S": S, "T": T, "r": 1.0, "sigma": 1.0}

    def mc(**kw):
        p = {**base, **kw}
        draws = z if common else rng.standard_normal(len(z))
        st = terminal(p["S"], p["T"], p["r"], p["sigma"], q, draws)
        pay = np.maximum(st - K, 0.0) if kind == "call" else np.maximum(K - st, 0.0)
        return np.exp(-p["r"] * p["T"]) * pay

    out = {}
    for name, key, sign in (("delta", "S", 1), ("vega", "sigma", 1), ("rho", "r", 1), ("theta", "T", -1)):
        h = bump * scales[key] * (0.01 if key in ("r",) else 1)
        diff = sign * (mc(**{key: base[key] + h}) - mc(**{key: base[key] - h})) / (2 * h)
        out[name] = _summary(diff)
    h = bump * S
    gamma = (mc(S=S + h) - 2 * mc() + mc(S=S - h)) / (h * h)
    out["gamma"] = _summary(gamma)
    return out
