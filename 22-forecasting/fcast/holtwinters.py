"""Holt–Winters exponential smoothing, additive and multiplicative seasonality, written as a state-space model.

With e_t the one-step forecast error, the additive model with damped trend is (Hyndman et al., 2008)

    y_t = ℓ_{t−1} + φ b_{t−1} + s_{t−m} + e_t
    ℓ_t = ℓ_{t−1} + φ b_{t−1} + α e_t
    b_t = φ b_{t−1} + β e_t                    (β = α β*, β* the textbook trend weight)
    s_t = s_{t−m} + γ e_t

and the multiplicative-seasonal one replaces s_{t−m} by a factor:

    y_t = (ℓ_{t−1} + φ b_{t−1}) s_{t−m} + e_t
    ℓ_t = ℓ_{t−1} + φ b_{t−1} + α e_t / s_{t−m}
    b_t = φ b_{t−1} + β e_t / s_{t−m}
    s_t = s_{t−m} + γ e_t / (ℓ_{t−1} + φ b_{t−1})

These are exactly the textbook smoothing recursions rearranged around the forecast error. The smoothing
weights are fitted by minimising the sum of squared one-step errors. Prediction intervals for the additive
model come from the closed form h-step variance σ²(1 + Σ c_j²); for the multiplicative model, which has no
closed form, from simulated future paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import optim

Z = {0.80: 1.2815515655446004, 0.95: 1.959963984540054}


@dataclass
class HWFit:
    seasonal: str  # "add" or "mul"
    m: int
    alpha: float
    beta: float  # error-correction form, = α β*
    gamma: float
    phi: float
    trend: bool
    level: float
    slope: float
    season: np.ndarray  # the last m seasonal states, oldest first, so season[0] is s_{T+1−m}
    sigma2: float
    sse: float
    n: int
    fitted: np.ndarray = field(repr=False)
    resid: np.ndarray = field(repr=False)
    nfev: int = 0
    criterion: str = "one-step"
    horizons: np.ndarray | None = field(default=None, repr=False)  # h values the errors below belong to
    herr: np.ndarray | None = field(default=None, repr=False)      # in-sample h-step errors, (len(horizons), n)

    @property
    def beta_star(self) -> float:
        return self.beta / self.alpha if self.alpha > 0 else 0.0

    def params(self) -> dict:
        return {"alpha": self.alpha, "beta_star": self.beta_star, "gamma": self.gamma, "phi": self.phi}


def initial_states(y: np.ndarray, m: int, seasonal: str, seasons: int = 4) -> tuple[float, float, np.ndarray]:
    """Level, slope and seasonal pattern from the first few whole seasons (a simple classical decomposition)."""
    k = max(2, min(seasons, len(y) // m))
    blocks = np.asarray(y[: k * m], float).reshape(k, m)
    means = blocks.mean(axis=1)
    slope = float((means[-1] - means[0]) / ((k - 1) * m))
    trendline = means[:, None] + slope * (np.arange(m) - (m - 1) / 2)[None, :]
    if seasonal == "add":
        s = (blocks - trendline).mean(axis=0)
        s -= s.mean()
    else:
        s = (blocks / trendline).mean(axis=0)
        s /= s.mean()
    level = float(means[0] - slope * (m - 1) / 2) - slope  # ℓ_0, one step before the first observation
    return level, slope, s


def run(y, m, seasonal, alpha, beta, gamma, phi, trend, l0, b0, s0):
    """One pass of the recursions. Returns fitted one-step forecasts and the final states. Pure Python floats."""
    y = np.asarray(y, float).tolist()
    s = list(map(float, s0))
    l, b = float(l0), float(b0) if trend else 0.0
    ph = phi if trend else 0.0
    be = beta if trend else 0.0
    fit = [0.0] * len(y)
    add = seasonal == "add"
    for t, yt in enumerate(y):
        st = s[t % m]
        base = l + ph * b
        f = base + st if add else base * st
        e = yt - f
        fit[t] = f
        if add:
            l = base + alpha * e
            b = ph * b + be * e
            s[t % m] = st + gamma * e
        else:
            l = base + alpha * e / st
            b = ph * b + be * e / st
            s[t % m] = st + gamma * e / base
    n = len(y)
    # rotate so that index 0 is the oldest seasonal state, s_{n−m+1} … s_n in order of use for h = 1..m
    k = n % m
    season = np.array(s[k:] + s[:k])
    return np.array(fit), l, b, season


def run_states(y, m, seasonal, alpha, beta, gamma, phi, trend, l0, b0, s0):
    """Like run(), but keeps every level, slope and the seasonal value written at each step."""
    y = np.asarray(y, float).tolist()
    n = len(y)
    s = list(map(float, s0))
    l, b = float(l0), float(b0) if trend else 0.0
    ph = phi if trend else 0.0
    be = beta if trend else 0.0
    L, Bv, S = [0.0] * n, [0.0] * n, [0.0] * n
    add = seasonal == "add"
    for t, yt in enumerate(y):
        st = s[t % m]
        base = l + ph * b
        e = yt - (base + st if add else base * st)
        if add:
            l = base + alpha * e
            b = ph * b + be * e
            s[t % m] = st + gamma * e
        else:
            l = base + alpha * e / st
            b = ph * b + be * e / st
            s[t % m] = st + gamma * e / base
        L[t], Bv[t], S[t] = l, b, s[t % m]
    return np.array(L), np.array(Bv), np.array(S)


def horizon_errors(y, m, seasonal, alpha, beta, gamma, phi, trend, l0, b0, s0, horizons, burn):
    """In-sample errors of the h-step forecasts made from every origin t ≥ burn: E[i, t] = y[t+h_i] − ŷ_{t+h_i|t}.

    The seasonal state a forecast from t uses for target t + h was last written at τ = t + h − m⌈h/m⌉ ≤ t.
    Entries whose target falls past the end of the data are NaN.
    """
    y = np.asarray(y, float)
    n = len(y)
    L, Bv, S = run_states(y, m, seasonal, alpha, beta, gamma, phi, trend, l0, b0, s0)
    s0 = np.asarray(s0, float)
    t = np.arange(burn, n)
    E = np.full((len(horizons), n), np.nan)
    for i, h in enumerate(horizons):
        ok = t + h < n
        tt = t[ok]
        tau = tt + h - m * int(np.ceil(h / m))
        seas = np.where(tau >= 0, S[np.maximum(tau, 0)], s0[(tt + h) % m])
        base = L[tt] + (_phi_sum(phi, np.array([h]))[0] * Bv[tt] if trend else 0.0)
        E[i, tt] = y[tt + h] - (base + seas if seasonal == "add" else base * seas)
    return E


def _unpack(u, trend, damped):
    alpha = float(optim.logistic(u[0]))
    gamma = float((1 - alpha) * optim.logistic(u[1]))  # admissible region 0 < γ < 1 − α
    beta = float(alpha * optim.logistic(u[2])) if trend else 0.0
    phi = float(0.8 + 0.18 * optim.logistic(u[3])) if (trend and damped) else 1.0
    return alpha, beta, gamma, phi


def fit(y, m: int, seasonal: str = "add", trend: bool = True, damped: bool = True, burn: int | None = None,
        horizons=None) -> HWFit:
    """Fit by minimising squared forecast errors with Nelder–Mead on transformed weights.

    By default the criterion is the textbook one, the one-step errors. With `horizons` (e.g. range(16, 40)) it is
    the mean squared error of the in-sample forecasts at those lead times instead, which is what a day-ahead
    forecaster is judged on. The first `burn` errors (default one season) are left out, since they mostly measure
    how good the heuristic starting states were.
    """
    y = np.asarray(y, float)
    l0, b0, s0 = initial_states(y, m, seasonal)
    burn = m if burn is None else burn

    hs = None if horizons is None else np.asarray(list(horizons), int)

    def sse(u):
        a, b, g, p = _unpack(u, trend, damped)
        if hs is None:
            f, *_ = run(y, m, seasonal, a, b, g, p, trend, l0, b0, s0)
            e = y[burn:] - f[burn:]
            v = float(e @ e)
        else:
            E = horizon_errors(y, m, seasonal, a, b, g, p, trend, l0, b0, s0, hs, burn)
            v = float(np.nanmean(E**2)) * (len(y) - burn)
        return v if np.isfinite(v) else 1e300

    k = 2 + (1 if trend else 0) + (1 if trend and damped else 0)
    u0 = np.array([optim.logit(0.3), optim.logit(0.1), optim.logit(0.05), 1.0][:k])
    res = optim.nelder_mead(sse, u0, step=1.0, tol=1e-10, maxiter=800)
    a, b, g, p = _unpack(res.x, trend, damped)
    f, l, bb, season = run(y, m, seasonal, a, b, g, p, trend, l0, b0, s0)
    e = y - f
    n_eff = len(y) - burn
    sigma2 = float(e[burn:] @ e[burn:]) / max(n_eff - k, 1)
    out = HWFit(seasonal, m, a, b, g, p, trend, l, bb, season, sigma2, res.fun, len(y), f, e, res.nfev)
    if hs is not None:
        out.criterion = f"{hs.min()}–{hs.max()} steps"
        out.horizons = hs
        out.herr = horizon_errors(y, m, seasonal, a, b, g, p, trend, l0, b0, s0, hs, burn)
    return out


def refilter(model: HWFit, y) -> HWFit:
    """Keep the fitted weights, run the recursions over a new stretch of data (used between re-estimations)."""
    y = np.asarray(y, float)
    l0, b0, s0 = initial_states(y, model.m, model.seasonal)
    f, l, b, season = run(y, model.m, model.seasonal, model.alpha, model.beta, model.gamma, model.phi,
                          model.trend, l0, b0, s0)
    e = y - f
    burn = model.m
    return HWFit(model.seasonal, model.m, model.alpha, model.beta, model.gamma, model.phi, model.trend, l, b,
                 season, model.sigma2, float(e[burn:] @ e[burn:]), len(y), f, e, 0, model.criterion,
                 model.horizons, model.herr)


def _phi_sum(phi: float, h: np.ndarray) -> np.ndarray:
    """φ + φ² + … + φ^h for each h (just h when φ = 1)."""
    if phi == 1.0:
        return h.astype(float)
    return phi * (1 - phi**h) / (1 - phi)


def point(model: HWFit, h: int) -> np.ndarray:
    hs = np.arange(1, h + 1)
    trend = model.level + (_phi_sum(model.phi, hs) * model.slope if model.trend else 0.0)
    s = model.season[(hs - 1) % model.m]
    return trend + s if model.seasonal == "add" else trend * s


def variance_additive(model: HWFit, h: int) -> np.ndarray:
    """σ² [1 + Σ_{j=1}^{h−1} c_j²],  c_j = α + β (φ + … + φ^j) + γ·[j is a multiple of m]."""
    j = np.arange(1, h)
    c = model.alpha + (model.beta * _phi_sum(model.phi, j) if model.trend else 0.0) + model.gamma * (j % model.m == 0)
    return model.sigma2 * np.r_[1.0, 1.0 + np.cumsum(c**2)]


def simulate(model: HWFit, h: int, n_paths: int = 2000, rng: np.random.Generator | None = None,
             bootstrap: bool = False) -> np.ndarray:
    """Future sample paths, shape (n_paths, h). Gaussian errors with the fitted σ², or resampled residuals."""
    rng = np.random.default_rng(0) if rng is None else rng
    if bootstrap:
        pool = model.resid[model.m :]
        E = rng.choice(pool, size=(n_paths, h))
    else:
        E = rng.standard_normal((n_paths, h)) * np.sqrt(model.sigma2)
    l = np.full(n_paths, model.level)
    b = np.full(n_paths, model.slope if model.trend else 0.0)
    S = np.tile(model.season, (n_paths, 1))
    ph = model.phi if model.trend else 0.0
    be = model.beta if model.trend else 0.0
    Y = np.empty((n_paths, h))
    for k in range(h):
        st = S[:, k % model.m].copy()
        base = l + ph * b
        e = E[:, k]
        if model.seasonal == "add":
            Y[:, k] = base + st + e
            l = base + model.alpha * e
            b = ph * b + be * e
            S[:, k % model.m] = st + model.gamma * e
        else:
            Y[:, k] = base * st + e
            l = base + model.alpha * e / st
            b = ph * b + be * e / st
            S[:, k % model.m] = st + model.gamma * e / base
    return Y


def forecast(model: HWFit, h: int, levels=(0.80, 0.95), n_paths: int = 2000, rng=None,
             empirical: bool = False) -> dict:
    """Point forecasts and central prediction intervals at each level, as {"mean", "lo": {level: …}, "hi": …}.

    Model-based intervals use the closed form (additive) or simulation (multiplicative). `empirical=True` uses the
    quantiles of the model's own in-sample errors at each lead time instead (needs a fit with `horizons`; lead
    times outside that range borrow the nearest one).
    """
    mean = point(model, h)
    out = {"mean": mean, "lo": {}, "hi": {}}
    if empirical:
        hs = model.horizons
        for a in levels:
            lo_q = np.nanquantile(model.herr, (1 - a) / 2, axis=1)
            hi_q = np.nanquantile(model.herr, (1 + a) / 2, axis=1)
            j = np.clip(np.searchsorted(hs, np.arange(1, h + 1)), 0, len(hs) - 1)
            out["lo"][a], out["hi"][a] = mean + lo_q[j], mean + hi_q[j]
        return out
    if model.seasonal == "add":
        sd = np.sqrt(variance_additive(model, h))
        for a in levels:
            out["lo"][a], out["hi"][a] = mean - Z[a] * sd, mean + Z[a] * sd
    else:
        Y = simulate(model, h, n_paths, rng)
        for a in levels:
            out["lo"][a], out["hi"][a] = np.quantile(Y, (1 - a) / 2, axis=0), np.quantile(Y, (1 + a) / 2, axis=0)
    return out
