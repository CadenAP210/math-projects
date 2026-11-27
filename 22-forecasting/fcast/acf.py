"""Autocorrelation, partial autocorrelation, differencing and stationarity tests.

Everything here is NumPy only so it runs in the browser. Conventions follow Box, Jenkins and Reinsel: the
sample autocovariance divides by n (not n − k), which keeps the autocovariance matrix positive semi-definite
and is what Yule–Walker needs.
"""

from __future__ import annotations

import math

import numpy as np


def acovf(x: np.ndarray, nlags: int) -> np.ndarray:
    """Sample autocovariances γ̂(0..nlags), each divided by n, computed with one FFT."""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    size = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(x, size)
    g = np.fft.irfft(f * np.conj(f), size)[: nlags + 1] / n
    return g


def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    g = acovf(x, nlags)
    return g / g[0]


def durbin_levinson(gamma: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the Yule–Walker equations of every order up to p.

    Returns (phi, pacf, sigma2): the order-p AR coefficients, the partial autocorrelations φ_kk for
    k = 0..p (φ_00 = 1) and the innovation variances v_0..v_p. O(p²) instead of O(p³).
    """
    gamma = np.asarray(gamma, float)
    phi = np.zeros(p)
    pacf = np.zeros(p + 1)
    pacf[0] = 1.0
    v = np.zeros(p + 1)
    v[0] = gamma[0]
    for k in range(1, p + 1):
        a = (gamma[k] - phi[: k - 1] @ gamma[k - 1 : 0 : -1]) / v[k - 1] if k > 1 else gamma[1] / gamma[0]
        new = phi.copy()
        new[k - 1] = a
        if k > 1:
            new[: k - 1] = phi[: k - 1] - a * phi[k - 2 :: -1][: k - 1]
        phi = new
        pacf[k] = a
        v[k] = v[k - 1] * (1 - a * a)
    return phi, pacf, v


def pacf(x: np.ndarray, nlags: int) -> np.ndarray:
    return durbin_levinson(acovf(x, nlags), nlags)[1]


def difference(x: np.ndarray, lag: int = 1, times: int = 1) -> np.ndarray:
    x = np.asarray(x, float)
    for _ in range(times):
        x = x[lag:] - x[:-lag]
    return x


def bartlett_band(n: int, r: np.ndarray, k: int) -> float:
    """95% band for the lag-k autocorrelation under the hypothesis that the true ACF is zero beyond lag k − 1."""
    return 1.96 * math.sqrt((1 + 2 * float(np.sum(r[1:k] ** 2))) / n)


# ---------------------------------------------------------------- chi-square tail for Ljung–Box
def _gammainc_upper(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x), series below a + 1 and Lentz continued fraction above."""
    if x <= 0:
        return 1.0
    lg = math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - lg))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - lg) * h


def chi2_sf(x: float, k: float) -> float:
    return _gammainc_upper(k / 2, x / 2)


def ljung_box(resid: np.ndarray, lags: int, dof: int = 0) -> tuple[float, float]:
    """Q = n(n+2) Σ r_k² / (n − k), compared with χ² on lags − dof degrees of freedom."""
    n = len(resid)
    r = acf(resid, lags)[1:]
    q = n * (n + 2) * float(np.sum(r**2 / (n - np.arange(1, lags + 1))))
    return q, chi2_sf(q, max(lags - dof, 1))


# ---------------------------------------------------------------- unit-root and stationarity tests
# MacKinnon (2010), "Critical values for cointegration tests", Table 1, one variable with a constant:
# c(T) = β∞ + β1/T + β2/T².
_ADF_C = {0.01: (-3.43035, -6.5393, -16.786), 0.05: (-2.86154, -2.8903, -4.234), 0.10: (-2.56677, -1.5384, -2.809)}
# Kwiatkowski, Phillips, Schmidt and Shin (1992), Table 1, level stationarity.
_KPSS_C = {0.10: 0.347, 0.05: 0.463, 0.025: 0.574, 0.01: 0.739}


def _ols(X: np.ndarray, y: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    s2 = float(e @ e) / (len(y) - X.shape[1])
    cov = s2 * np.linalg.inv(X.T @ X)
    return beta, e, cov


def adf(x: np.ndarray, lags: int | None = None) -> dict:
    """Augmented Dickey–Fuller with a constant: Δy_t = α + γ y_{t−1} + Σ β_i Δy_{t−i} + e_t, H0: γ = 0 (a unit root).

    The default lag count is Schwert's 12 (n/100)^(1/4). A statistic below the critical value rejects the unit root.
    """
    x = np.asarray(x, float)
    n = len(x)
    p = int(12 * (n / 100) ** 0.25) if lags is None else lags
    dx = np.diff(x)
    y = dx[p:]
    cols = [np.ones(len(y)), x[p:-1]] + [dx[p - i : -i] for i in range(1, p + 1)]
    X = np.column_stack(cols)
    beta, _, cov = _ols(X, y)
    stat = beta[1] / math.sqrt(cov[1, 1])
    T = len(y)
    crit = {a: b0 + b1 / T + b2 / T**2 for a, (b0, b1, b2) in _ADF_C.items()}
    return {"stat": float(stat), "lags": p, "nobs": T, "crit": crit, "unit_root_rejected_5": bool(stat < crit[0.05])}


def kpss(x: np.ndarray, lags: int | None = None) -> dict:
    """KPSS level-stationarity test, H0: stationary. η = Σ S_t² / (n² σ̂²_LR), Newey–West long-run variance.

    The default bandwidth is the KPSS paper's 'l12' rule, 12 (n/100)^(1/4). A statistic above the critical value
    rejects stationarity.
    """
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    L = int(12 * (n / 100) ** 0.25) if lags is None else lags
    s = np.cumsum(e)
    g = acovf(e, L) * n / n  # divides by n, as KPSS
    lr = g[0] + 2 * float(np.sum((1 - np.arange(1, L + 1) / (L + 1)) * g[1:]))
    stat = float(np.sum(s**2) / (n * n * lr))
    return {"stat": stat, "lags": L, "crit": dict(_KPSS_C), "stationarity_rejected_5": bool(stat > _KPSS_C[0.05])}
