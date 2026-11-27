"""How uncertain is a Sharpe ratio?

For T independent returns with Sharpe ratio SR (per period), Lo (2002) gives the asymptotic standard error

    SE(SR̂) = √((1 + SR²/2) / T),

and Mertens (2002) extends it to non-normal returns with skewness γ₃ and kurtosis γ₄:

    SE(SR̂) = √((1 + SR²/2 − γ₃·SR + (γ₄ − 3)/4·SR²) / T).

Annualising by √252 assumes returns are uncorrelated from day to day. Lo's correction for autocorrelation
ρ_k replaces √q by q/√(q + 2 Σ_{k<q} (q − k) ρ_k) for q-day aggregation.

Daily returns are neither normal nor independent (volatility clusters), so the main interval here is a
stationary bootstrap (Politis and Romano, 1994): resample blocks of random geometric length (mean b days)
that wrap around the series, which keeps short-range dependence and still gives a stationary resample. A
paired bootstrap of two strategies over the same days gives an interval for the difference of their Sharpe
ratios, which is the honest way to ask whether one beat the other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import dist

ANNUAL = 252


def sharpe(excess, periods: int = ANNUAL) -> float:
    x = np.asarray(excess, float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd * math.sqrt(periods)) if sd > 0 else 0.0


def se_lo(sr_annual: float, T: int, periods: int = ANNUAL) -> float:
    s = sr_annual / math.sqrt(periods)
    return math.sqrt((1 + s * s / 2) / T) * math.sqrt(periods)


def se_mertens(excess, periods: int = ANNUAL) -> float:
    x = np.asarray(excess, float)
    T = len(x)
    d = x - x.mean()
    m2 = (d**2).mean()
    g3 = (d**3).mean() / m2**1.5
    g4 = (d**4).mean() / m2**2
    s = x.mean() / x.std(ddof=1)
    v = (1 + s * s / 2 - g3 * s + (g4 - 3) / 4 * s * s) / T
    return math.sqrt(max(v, 0)) * math.sqrt(periods)


def lo_annualisation(excess, q: int = ANNUAL) -> float:
    """Lo's factor η(q) replacing √q, using sample autocorrelations up to lag q − 1."""
    x = np.asarray(excess, float) - np.mean(excess)
    v = x @ x
    s = 0.0
    for k in range(1, q):
        rho = (x[k:] @ x[:-k]) / v
        s += (q - k) * rho
    return q / math.sqrt(max(q + 2 * s, 1e-12))


def stationary_indices(T: int, n_boot: int, block: float, rng) -> np.ndarray:
    """n_boot × T index arrays: each position either continues the current block (prob 1 − 1/block) or jumps to a
    uniformly random start."""
    start = rng.integers(0, T, (n_boot, T))
    jump = rng.random((n_boot, T)) < 1 / block
    jump[:, 0] = True
    # position of the last jump at or before t, then offset from it
    pos = np.where(jump, np.arange(T), 0)
    np.maximum.accumulate(pos, axis=1, out=pos)
    base = np.take_along_axis(start, pos, axis=1)
    return (base + (np.arange(T) - pos)) % T


@dataclass
class Interval:
    estimate: float
    low: float
    high: float
    se: float
    method: str


def bootstrap(excess, n_boot: int = 2000, block: float = 21.0, level: float = 0.95, seed: int = 0, periods: int = ANNUAL) -> tuple[Interval, np.ndarray]:
    x = np.asarray(excess, float)
    rng = np.random.default_rng(seed)
    idx = stationary_indices(len(x), n_boot, block, rng)
    xb = x[idx]
    srs = xb.mean(1) / xb.std(1, ddof=1) * math.sqrt(periods)
    a = (1 - level) / 2
    est = sharpe(x, periods)
    lo, hi = np.quantile(srs, [a, 1 - a])
    return Interval(est, float(lo), float(hi), float(srs.std(ddof=1)), f"stationary bootstrap, mean block {block:g} days"), srs


def bootstrap_difference(x1, x2, n_boot: int = 2000, block: float = 21.0, level: float = 0.95, seed: int = 0, periods: int = ANNUAL):
    """Paired resampling: the same days for both strategies, so their common market exposure cancels."""
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    rng = np.random.default_rng(seed)
    idx = stationary_indices(len(x1), n_boot, block, rng)
    a, b = x1[idx], x2[idx]
    d = (a.mean(1) / a.std(1, ddof=1) - b.mean(1) / b.std(1, ddof=1)) * math.sqrt(periods)
    est = sharpe(x1, periods) - sharpe(x2, periods)
    q = (1 - level) / 2
    lo, hi = np.quantile(d, [q, 1 - q])
    # two-sided p-value from the bootstrap distribution recentred at zero
    p = float(np.mean(np.abs(d - d.mean()) >= abs(est)))
    return Interval(est, float(lo), float(hi), float(d.std(ddof=1)), "paired stationary bootstrap"), p


def normal_interval(sr: float, se: float, level: float = 0.95, method: str = "") -> Interval:
    z = float(dist.norm_ppf(0.5 + level / 2))
    return Interval(sr, sr - z * se, sr + z * se, se, method)


def years_to_detect(sr_annual: float, z: float = 1.96) -> float:
    """Years of daily data before a Sharpe ratio this size is z standard errors from zero (IID, Lo):
    T·periods ≈ z²(1 + SR²/2)/SR² days with SR per day."""
    s = sr_annual / math.sqrt(ANNUAL)
    if s == 0:
        return math.inf
    return z * z * (1 + s * s / 2) / (s * s) / ANNUAL
