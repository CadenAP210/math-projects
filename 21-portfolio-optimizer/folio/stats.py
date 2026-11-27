"""Testing the normal assumption on daily returns, and the fat-tailed Student t fit used instead.

Jarque–Bera combines sample skewness S and excess kurtosis K:  JB = T/6 (S² + K²/4), which is χ²(2) under
normality. With thousands of days even a small departure is overwhelming, so the more telling numbers are the
tail counts: how many days fell more than k standard deviations from the mean, against the T·2Φ(−k) a
normal distribution predicts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import dist


@dataclass
class Moments:
    mean: float
    sd: float
    skew: float
    exkurt: float
    jb: float
    jb_p: float


def moments(x) -> Moments:
    x = np.asarray(x, float)
    T = len(x)
    m = x.mean()
    d = x - m
    m2 = (d**2).mean()
    S = (d**3).mean() / m2**1.5
    K = (d**4).mean() / m2**2 - 3
    jb = T / 6 * (S**2 + K**2 / 4)
    return Moments(float(m), float(math.sqrt(m2 * T / (T - 1))), float(S), float(K), float(jb), dist.chi2_sf(jb, 2))


def tail_counts(x, ks=(3, 4, 5, 6)) -> list[dict]:
    x = np.asarray(x, float)
    z = (x - x.mean()) / x.std(ddof=1)
    T = len(x)
    out = []
    for k in ks:
        p = float(2 * dist.norm_cdf(-k))
        out.append({"k": k, "seen": int((np.abs(z) > k).sum()), "expected": T * p, "one_in_days": 1 / p})
    return out


@dataclass
class TFit:
    nu: float
    loc: float
    scale: float
    loglik: float


def _t_loglik(x, nu, loc, scale):
    z = (x - loc) / scale
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi) - math.log(scale)
    return float(len(x) * c - (nu + 1) / 2 * np.log1p(z * z / nu).sum())


def _em_loc_scale(x, nu, loc, scale, iters=200):
    """For fixed ν, EM for the t location and scale: the t is a normal whose precision is Gamma-distributed,
    and each day's expected precision weight is (ν + 1)/(ν + z²)."""
    for _ in range(iters):
        z2 = ((x - loc) / scale) ** 2
        w = (nu + 1) / (nu + z2)
        loc_new = (w * x).sum() / w.sum()
        scale_new = math.sqrt((w * (x - loc_new) ** 2).mean())
        if abs(loc_new - loc) < 1e-14 * scale and abs(scale_new / scale - 1) < 1e-12:
            return loc_new, scale_new
        loc, scale = loc_new, scale_new
    return loc, scale


def fit_t(x) -> TFit:
    """Maximum likelihood (ν, loc, scale): golden-section search over log ν of the profile likelihood."""
    x = np.asarray(x, float)
    start = (float(np.median(x)), float(x.std()))

    def profile(lognu):
        nu = math.exp(lognu)
        loc, scale = _em_loc_scale(x, nu, *start)
        return _t_loglik(x, nu, loc, scale), loc, scale

    a, b = math.log(1.05), math.log(200.0)
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = profile(c)[0], profile(d)[0]
    while b - a > 1e-7:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = profile(c)[0]
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = profile(d)[0]
    lognu = (a + b) / 2
    ll, loc, scale = profile(lognu)
    return TFit(math.exp(lognu), loc, scale, ll)


def normal_loglik(x) -> float:
    x = np.asarray(x, float)
    s2 = x.var()
    return float(-len(x) / 2 * (math.log(2 * math.pi * s2) + 1))


def qq(x, n_points: int = 200, nu: float | None = None) -> dict:
    """Sample quantiles of the standardised series against normal (or t) quantiles, thinned for plotting but
    always keeping the 10 most extreme points on each side, which are the ones that matter."""
    x = np.sort((np.asarray(x, float) - np.mean(x)) / np.std(x, ddof=1))
    T = len(x)
    p = (np.arange(1, T + 1) - 0.5) / T
    keep = np.unique(np.r_[np.arange(10), np.linspace(0, T - 1, n_points).astype(int), np.arange(T - 10, T)])
    theo = dist.norm_ppf(p[keep])
    out = {"normal": theo.tolist(), "sample": x[keep].tolist()}
    if nu is not None:
        out["t"] = (dist.t_ppf(p[keep], nu) * math.sqrt((nu - 2) / nu)).tolist()  # unit-variance t
    return out
