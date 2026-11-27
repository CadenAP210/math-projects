"""The few distribution functions the project needs, written out so the browser needs only numpy.

Normal: erf from the math module, the inverse by Acklam's rational approximation polished with two Halley
steps (full double precision). Student t: the CDF is a regularized incomplete beta function, evaluated by its
continued fraction (Lentz's method); the quantile is found by Newton steps on that CDF. Chi-square tail
probabilities use the regularized upper incomplete gamma function.
"""

from __future__ import annotations

import math

import numpy as np

SQRT2 = math.sqrt(2.0)


def norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x, float) ** 2) / math.sqrt(2 * math.pi)


def norm_cdf(x):
    x = np.asarray(x, float)
    return 0.5 * np.vectorize(math.erfc)(-x / SQRT2)


_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)


def _ppf1(p: float) -> float:
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    if p > 0.5:
        return -_ppf1(1 - p)
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        x = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / (
            (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1
        )
    else:
        q = p - 0.5
        r = q * q
        x = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / (
            ((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1
        )
    for _ in range(2):  # Halley refinement
        e = 0.5 * math.erfc(-x / SQRT2) - p
        u = e * math.sqrt(2 * math.pi) * math.exp(x * x / 2)
        x -= u / (1 + x * u / 2)
    return x


def norm_ppf(p):
    return np.vectorize(_ppf1, otypes=[float])(p) if np.ndim(p) else _ppf1(float(p))


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_pdf(x, nu: float):
    x = np.asarray(x, float)
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    return np.exp(c - (nu + 1) / 2 * np.log1p(x * x / nu))


def _t_cdf1(x: float, nu: float) -> float:
    tail = 0.5 * betainc(nu / 2, 0.5, nu / (nu + x * x))
    return 1 - tail if x > 0 else tail


def t_cdf(x, nu: float):
    return np.vectorize(lambda v: _t_cdf1(v, nu), otypes=[float])(x) if np.ndim(x) else _t_cdf1(float(x), nu)


def _t_ppf1(p: float, nu: float) -> float:
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    if p > 0.5:
        return -_t_ppf1(1 - p, nu)
    # start from the normal quantile, stretched toward the t tail, then Newton on the CDF (in log space far out)
    z = _ppf1(p)
    x = z * (1 + (z * z + 1) / (4 * nu))
    for _ in range(100):
        f = _t_cdf1(x, nu)
        g = float(t_pdf(x, nu))
        step = (math.log(f) - math.log(p)) * f / g if f > 0 else -1.0
        x_new = x - step
        if x_new > 0:  # stay on the lower half
            x_new = x / 2
        if abs(x_new - x) < 1e-13 * max(1.0, abs(x)):
            return x_new
        x = x_new
    return x


def t_ppf(p, nu: float):
    return np.vectorize(lambda v: _t_ppf1(v, nu), otypes=[float])(p) if np.ndim(p) else _t_ppf1(float(p), nu)


def gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x): series below a + 1, continued fraction above."""
    if x <= 0:
        return 1.0
    lg = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        s = term = 1 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= x / n
            s += term
            if abs(term) < abs(s) * 1e-16:
                break
        return max(0.0, 1 - s * math.exp(lg))
    tiny = 1e-300
    b = x + 1 - a
    c, d = 1 / tiny, 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1) < 1e-16:
            break
    return math.exp(lg) * h


def chi2_sf(x: float, df: int) -> float:
    return gammaincc(df / 2, x / 2)
