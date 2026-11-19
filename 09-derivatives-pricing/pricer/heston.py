"""Step 5: Heston stochastic volatility, priced by Fourier inversion, simulated, and calibrated.

Under the risk-neutral measure
    dS = (r - q) S dt + sqrt(v) S dW1,
    dv = kappa (theta - v) dt + xi sqrt(v) dW2,     d<W1, W2> = rho dt.
The variance v reverts to theta at speed kappa, with volatility of volatility xi. A negative rho
(the stock falls as volatility rises) skews the implied-volatility smile, as in equity markets.

Pricing: the characteristic function of X = ln(S_T / S_0) - (r - q) T is known in closed form,
phi(u) = exp(C(u) + D(u) v0). This is written in the "little trap" form of Albrecher et al.
(2007), which never crosses the branch cut of the complex logarithm. Lewis's (2001) formula then
gives a call as one real integral:
    C = S e^{-qT} - sqrt(S K) e^{-(r+q)T/2} / pi * int_0^inf Re[e^{i u k} phi(u - i/2)] / (u^2 + 1/4) du,
with k = ln(S / K) + (r - q) T. The integral is done by Gauss-Legendre on a mapped interval,
for every strike at once.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from pricer import black_scholes as bs

# u = L t / (1 - t) maps t in (0, 1) onto (0, inf); L sets where the nodes concentrate.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(160)
_T = 0.5 * (_NODES + 1)
_W = 0.5 * _WEIGHTS


@dataclass
class Params:
    v0: float  # current variance
    kappa: float  # speed of mean reversion
    theta: float  # long-run variance
    xi: float  # volatility of variance
    rho: float  # correlation of stock and variance shocks

    def array(self):
        return np.array([self.v0, self.kappa, self.theta, self.xi, self.rho])

    def feller(self) -> float:
        """2 kappa theta / xi^2: above 1, the variance never touches zero."""
        return 2 * self.kappa * self.theta / self.xi**2


def char_func(u, T, p: Params):
    """E[exp(i u X)] for X = ln(S_T/S_0) - (r - q) T; u may be complex and an array."""
    u = np.asarray(u, dtype=complex)
    a = p.kappa - 1j * p.rho * p.xi * u
    d = np.sqrt(a * a + p.xi**2 * (1j * u + u * u))
    g = (a - d) / (a + d)
    e = np.exp(-d * T)
    C = p.kappa * p.theta / p.xi**2 * ((a - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (a - d) / p.xi**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * p.v0)


def call_price(S, K, T, r, q, p: Params):
    """Heston call prices for an array of strikes at one expiry."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    scale = max(1.0, 1.0 / np.sqrt(max(p.theta, p.v0) * T))  # short expiries need a wider frequency range
    u = scale * _T / (1 - _T)
    du = scale / (1 - _T) ** 2
    phi = char_func(u - 0.5j, T, p)
    k = np.log(S / K) + (r - q) * T
    integrand = np.real(np.exp(1j * np.outer(k, u)) * phi) / (u * u + 0.25)
    integral = integrand @ (_W * du)
    return S * np.exp(-q * T) - np.sqrt(S * K) * np.exp(-(r + q) * T / 2) / np.pi * integral


def price(S, K, T, r, q, p: Params, kind="call"):
    c = call_price(S, K, T, r, q, p)
    if kind == "call":
        return c
    return c - S * np.exp(-q * T) + np.asarray(K) * np.exp(-r * T)  # put-call parity


def implied_vols(S, K, T, r, q, p: Params):
    """The Black-Scholes implied volatility of each Heston price: the model's smile."""
    calls = call_price(S, K, T, r, q, p)
    out = []
    for k, c in zip(np.atleast_1d(K), calls):
        # Out-of-the-money options carry the most information; use the put below the forward.
        if k < S * np.exp((r - q) * T):
            out.append(bs.implied_vol(c - S * np.exp(-q * T) + k * np.exp(-r * T), S, k, T, r, q, "put"))
        else:
            out.append(bs.implied_vol(c, S, k, T, r, q, "call"))
    return np.array(out)


def simulate(S, T, r, q, p: Params, n=100_000, steps=200, rng=None):
    """Terminal prices by full-truncation Euler: negative variance is clipped to zero in the drift and diffusion.

    The log price is stepped exactly given the variance, so the only error is in the variance path.
    """
    rng = rng or np.random.default_rng()
    dt = T / steps
    x = np.zeros(n)
    v = np.full(n, p.v0)
    for _ in range(steps):
        z1 = rng.standard_normal(n)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(n)
        vp = np.maximum(v, 0.0)
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        v += p.kappa * (p.theta - vp) * dt + p.xi * np.sqrt(vp * dt) * z2
    return S * np.exp(x)


LOWER = np.array([1e-4, 0.05, 1e-4, 0.01, -0.99])
UPPER = np.array([1.0, 15.0, 1.0, 3.0, 0.5])
START = Params(v0=0.04, kappa=2.0, theta=0.04, xi=0.6, rho=-0.6)


@dataclass
class Fit:
    params: Params
    rmse_vol: float  # root mean square implied-volatility error, in vol points (0.01 = 1%)
    residuals: np.ndarray
    iterations: int


def calibrate(quotes, S, r=0.0, q=0.0, start: Params = START) -> Fit:
    """Least squares on implied volatilities: quotes are (T, K, implied vol) or (T, K, vol, r_T, q_T).

    A real chain has its own rate and dividend yield per expiry (see pricer.market); synthetic
    quotes can use one r and q for all.

    Fitting volatilities, not prices, weighs every option alike: a price error of one cent means far
    more on a cheap far-out option than on an expensive one near the money.
    """
    by_expiry: dict = {}
    for quote in sorted(quotes):
        T, K, vol = quote[:3]
        rate, div = quote[3:5] if len(quote) == 5 else (r, q)
        entry = by_expiry.setdefault(T, ([], [], rate, div))
        entry[0].append(K)
        entry[1].append(vol)

    def residuals(x):
        p = Params(*x)
        out = []
        for T, (ks, vols, rate, div) in by_expiry.items():
            model = implied_vols(S, np.array(ks), T, rate, div, p)
            out.append(np.nan_to_num(model - np.array(vols), nan=1.0))
        return np.concatenate(out)

    res = least_squares(residuals, start.array(), bounds=(LOWER, UPPER), x_scale="jac", max_nfev=300)
    r_final = residuals(res.x)
    return Fit(Params(*res.x), float(np.sqrt(np.mean(r_final**2))), r_final, int(res.nfev))


def as_dict(p: Params):
    return {k: round(float(v), 6) for k, v in asdict(p).items()}
