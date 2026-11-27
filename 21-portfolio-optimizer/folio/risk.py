"""Value at Risk and Expected Shortfall, four ways, and the tests that check a VaR forecast after the fact.

With losses L = −(portfolio return) and level α (say 99%):

    VaR_α  = the α-quantile of L: a loss exceeded on only (1 − α) of days,
    CVaR_α = E[L | L ≥ VaR_α], the average loss on those days (Expected Shortfall).

Rockafellar and Uryasev's identity, CVaR_α = min_v { v + E[(L − v)⁺]/(1 − α) }, holds with the minimum at
v = VaR_α. Historical CVaR below is computed straight from it, so it agrees exactly with the linear program in
cvar.py.

Methods
    historical    empirical quantile of the last W days' losses;
    normal        μ and σ of the window: VaR = −μ + σ z_α, CVaR = −μ + σ φ(z_α)/(1 − α);
    student t     t fitted by maximum likelihood: VaR = −loc + s q_ν, CVaR = −loc + s (ν + q²)/(ν − 1) f_ν(q)/(1 − α);
    ewma          normal with RiskMetrics volatility σ²_t = λσ²_{t−1} + (1 − λ) r²_{t−1}, λ = 0.94;
    monte carlo   simulate the assets from a multivariate normal or t fitted to the window, then read off the
                  quantile of the simulated portfolio.

Backtests (x exceedances in T days, expected rate p = 1 − α)
    Kupiec POF          LR = −2 ln[(1−p)^{T−x} p^x] + 2 ln[(1−x/T)^{T−x} (x/T)^x]  ~ χ²(1)
    Christoffersen      do exceedances cluster? Compare P(hit | hit yesterday) with P(hit | none),
                        LR_ind ~ χ²(1); LR_cc = LR_pof + LR_ind ~ χ²(2)
    Basel traffic light 99% VaR over 250 days: green ≤ 4 exceedances, yellow 5–9, red ≥ 10.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import dist
from .stats import fit_t


def _quantile(losses: np.ndarray, alpha: float) -> float:
    """Lower α-quantile: the smallest v with at least α·T losses ≤ v."""
    s = np.sort(losses)
    k = max(int(math.ceil(alpha * len(s))) - 1, 0)
    return float(s[k])


def historical(returns, alpha: float = 0.99) -> tuple[float, float]:
    L = -np.asarray(returns, float)
    v = _quantile(L, alpha)
    cvar = v + np.maximum(L - v, 0).mean() / (1 - alpha)
    return v, float(cvar)


def normal(returns, alpha: float = 0.99) -> tuple[float, float]:
    r = np.asarray(returns, float)
    mu, sd = r.mean(), r.std(ddof=1)
    z = dist.norm_ppf(alpha)
    return float(-mu + sd * z), float(-mu + sd * dist.norm_pdf(z) / (1 - alpha))


def student_t(returns, alpha: float = 0.99, fit=None) -> tuple[float, float]:
    f = fit or fit_t(returns)
    nu = f.nu
    q = dist.t_ppf(alpha, nu)
    es = (nu + q * q) / (nu - 1) * float(dist.t_pdf(q, nu)) / (1 - alpha) if nu > 1 else math.inf
    return float(-f.loc + f.scale * q), float(-f.loc + f.scale * es)


def cornish_fisher(returns, alpha: float = 0.99) -> float:
    """Normal VaR with the quantile corrected for skewness S and excess kurtosis K."""
    r = np.asarray(returns, float)
    d = r - r.mean()
    m2 = (d**2).mean()
    S = (d**3).mean() / m2**1.5
    K = (d**4).mean() / m2**2 - 3
    z = -dist.norm_ppf(alpha)  # lower tail of returns
    zc = z + (z * z - 1) * S / 6 + (z**3 - 3 * z) * K / 24 - (2 * z**3 - 5 * z) * S * S / 36
    return float(-(r.mean() + r.std(ddof=1) * zc))


def ewma_sigma(returns, lam: float = 0.94, seed_days: int = 30) -> np.ndarray:
    """σ_t for each day t using returns before t only. Seeded with the variance of the first seed_days."""
    r = np.asarray(returns, float)
    s2 = np.empty(len(r))
    s2[0] = np.mean(r[:seed_days] ** 2)
    for t in range(1, len(r)):
        s2[t] = lam * s2[t - 1] + (1 - lam) * r[t - 1] ** 2
    return np.sqrt(s2)


def monte_carlo(R_window, w, alpha: float = 0.99, n_sims: int = 20000, kind: str = "normal", nu: float = 5.0, seed: int = 0):
    """Simulate asset log returns from a multivariate normal or t (same mean and covariance as the window),
    turn them into the portfolio's simple return, and read off VaR and CVaR."""
    R = np.asarray(R_window, float)
    mu, S = R.mean(0), np.cov(R.T)
    Lc = np.linalg.cholesky(S + 1e-12 * np.eye(len(S)))
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n_sims, len(mu)))
    if kind == "t":
        g = rng.chisquare(nu, n_sims) / nu
        Z = Z / np.sqrt(g)[:, None] * math.sqrt((nu - 2) / nu)
    sims = mu + Z @ Lc.T
    port = np.expm1(sims) @ w
    return historical(port, alpha)


# ---------- rolling forecasts ----------

METHODS = ("historical", "normal", "student_t", "ewma", "filtered")


def rolling_var(r, alpha: float = 0.99, window: int = 500, method: str = "historical", lam: float = 0.94, refit_every: int = 20):
    """VaR and CVaR forecasts for day t from days t − window .. t − 1 only. Returns (start, var, cvar) where
    var[i] is the forecast for day start + i.

    'filtered' is filtered historical simulation: divide each past return by its EWMA σ, take the historical
    quantile of those standardised returns, and scale by today's σ. It keeps the empirical tail shape and lets
    the volatility move."""
    r = np.asarray(r, float)
    T = len(r)
    start = window
    var = np.empty(T - start)
    cvar = np.empty(T - start)
    if method in ("ewma", "filtered"):
        sig = ewma_sigma(r, lam)
    if method == "ewma":
        z = dist.norm_ppf(alpha)
        var[:] = sig[start:] * z
        cvar[:] = sig[start:] * dist.norm_pdf(z) / (1 - alpha)
        return start, var, cvar
    if method == "filtered":
        std = r / sig
        for i, t in enumerate(range(start, T)):
            v, c = historical(std[t - window : t], alpha)
            var[i], cvar[i] = v * sig[t], c * sig[t]
        return start, var, cvar
    if method == "historical":
        # rolling order statistic: maintain a sorted window, insert and delete by bisection
        L = -r
        k = max(int(math.ceil(alpha * window)) - 1, 0)
        win = np.sort(L[:window]).tolist()
        import bisect

        for i, t in enumerate(range(start, T)):
            v = win[k]
            tail = win[k:]
            var[i] = v
            cvar[i] = v + (sum(tail) - v * len(tail)) / (window * (1 - alpha))
            if t < T:
                del win[bisect.bisect_left(win, L[t - window])]
                bisect.insort(win, L[t])
        return start, var, cvar
    if method == "normal":
        z = dist.norm_ppf(alpha)
        c = np.cumsum(np.r_[0, r])
        c2 = np.cumsum(np.r_[0, r * r])
        s1 = c[start:T] - c[: T - start]
        s2 = c2[start:T] - c2[: T - start]
        mu = s1 / window
        sd = np.sqrt(np.maximum(s2 - window * mu**2, 0) / (window - 1))
        var[:] = -mu + sd * z
        cvar[:] = -mu + sd * dist.norm_pdf(z) / (1 - alpha)
        return start, var, cvar
    if method == "student_t":
        fit = None
        for i, t in enumerate(range(start, T)):
            if i % refit_every == 0:
                fit = fit_t(r[t - window : t])
                q = dist.t_ppf(alpha, fit.nu)
                es = (fit.nu + q * q) / (fit.nu - 1) * float(dist.t_pdf(q, fit.nu)) / (1 - alpha)
            var[i] = -fit.loc + fit.scale * q
            cvar[i] = -fit.loc + fit.scale * es
        return start, var, cvar
    raise ValueError(method)


# ---------- backtests ----------


@dataclass
class Backtest:
    T: int
    expected: float
    exceedances: int
    rate: float
    kupiec_lr: float
    kupiec_p: float
    christoffersen_lr: float
    christoffersen_p: float
    cc_lr: float
    cc_p: float
    n01: int
    n11: int
    zones: dict  # Basel 250-day windows: counts of green / yellow / red


def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def kupiec(x: int, T: int, p: float) -> tuple[float, float]:
    ph = x / T
    lr = -2 * (_xlogy(T - x, 1 - p) + _xlogy(x, p) - _xlogy(T - x, 1 - ph) - _xlogy(x, ph))
    lr = max(lr, 0.0)
    return lr, dist.chi2_sf(lr, 1)


def christoffersen(hits: np.ndarray) -> tuple[float, float, int, int]:
    h = np.asarray(hits, bool).astype(int)
    prev, cur = h[:-1], h[1:]
    n00 = int(((prev == 0) & (cur == 0)).sum())
    n01 = int(((prev == 0) & (cur == 1)).sum())
    n10 = int(((prev == 1) & (cur == 0)).sum())
    n11 = int(((prev == 1) & (cur == 1)).sum())
    pi0 = n01 / max(n00 + n01, 1)
    pi1 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    l_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    l_alt = _xlogy(n00, 1 - pi0) + _xlogy(n01, pi0) + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1)
    lr = max(-2 * (l_null - l_alt), 0.0)
    return lr, dist.chi2_sf(lr, 1), n01, n11


def basel_zones(hits: np.ndarray, window: int = 250) -> dict:
    h = np.asarray(hits, int)
    if len(h) < window:
        return {"green": 0, "yellow": 0, "red": 0}
    c = np.convolve(h, np.ones(window, int), "valid")
    return {"green": int((c <= 4).sum()), "yellow": int(((c >= 5) & (c <= 9)).sum()), "red": int((c >= 10).sum())}


def backtest(returns, var, alpha: float = 0.99) -> Backtest:
    r = np.asarray(returns, float)
    hits = -r > np.asarray(var, float)
    T, x, p = len(r), int(hits.sum()), 1 - alpha
    klr, kp = kupiec(x, T, p)
    clr, cp, n01, n11 = christoffersen(hits)
    cc = klr + clr
    return Backtest(T, T * p, x, x / T, klr, kp, clr, cp, cc, dist.chi2_sf(cc, 2), n01, n11,
                    basel_zones(hits) if abs(alpha - 0.99) < 1e-9 else {})
