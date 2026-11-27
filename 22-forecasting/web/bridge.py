"""The web page's entry points. Each takes and returns plain JSON-friendly values.

The hourly series is loaded once. Days are passed as local date ordinals; an issue day D means "standing at
09:00 local on D, forecast all of D + 1".
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time

import numpy as np

from fcast import acf as A
from fcast import ar as AR
from fcast import arima as M
from fcast import data
from fcast import holtwinters as HW
from fcast import models as MD

_s = None


def _series():
    global _s
    if _s is None:
        _s = data.load()
    return _s


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return round(x, 6) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def _iso(ordinal: int) -> str:
    return dt.date.fromordinal(int(ordinal)).isoformat()


def _issue(day: int):
    s = _series()
    T = int(np.nonzero((s.date == day) & (s.hour == 9))[0][0])
    tg = np.nonzero(s.date == day + 1)[0]
    return T, tg


def warm():
    t0 = time.perf_counter()
    s = _series()
    return _clean({"hours": len(s), "first": int(s.date[0]), "last": int(s.date[-1]),
                   "first_iso": _iso(s.date[0]), "last_iso": _iso(s.date[-1]), "ms": _ms(t0)})


def window(end: int, days: int = 14):
    """Hourly demand, FPL's forecast and temperatures for the `days` local days ending with `end`."""
    t0 = time.perf_counter()
    s = _series()
    idx = np.nonzero((s.date > end - days) & (s.date <= end))[0]
    rep = set(s.repaired)
    return _clean({
        "date": s.date[idx], "hour": s.hour[idx], "demand": np.round(s.demand[idx]), "fpl": np.round(s.fpl[idx]),
        "temp": np.round(s.temp[idx], 1), "temp_fc": np.round(s.temp_fc[idx], 1),
        "repaired": [int(i - idx[0]) for i in idx if i in rep], "holiday": s.holiday[idx], "ms": _ms(t0),
    })


def correlogram(end: int, weeks: int = 26, lag24: bool = False, lag1: bool = False, nlags: int = 24 * 8):
    """ACF and PACF of log demand over a window, after the chosen differencing, with ADF and KPSS."""
    t0 = time.perf_counter()
    s = _series()
    idx = np.nonzero(s.date <= end)[0][-weeks * 168 :]
    x = np.log(s.demand[idx])
    if lag24:
        x = A.difference(x, 24)
    if lag1:
        x = A.difference(x, 1)
    r = A.acf(x, nlags)
    pa = A.pacf(x, nlags)
    ad, kp = A.adf(x), A.kpss(x)
    return _clean({"acf": r, "pacf": pa, "band": 1.96 / math.sqrt(len(x)), "n": len(x),
                   "adf": ad["stat"], "adf_crit": ad["crit"][0.05], "kpss": kp["stat"], "kpss_crit": 0.463,
                   "ms": _ms(t0)})


def ar_fit(end: int, p: int = 26, weeks: int = 52):
    """AR(p) on log demand differenced at 24 h, by Yule–Walker and by least squares."""
    t0 = time.perf_counter()
    s = _series()
    idx = np.nonzero(s.date <= end)[0][-weeks * 168 :]
    x = A.difference(np.log(s.demand[idx]), 24)
    t1 = time.perf_counter()
    yw = AR.yule_walker(x, p)
    ms_yw = _ms(t1)
    t1 = time.perf_counter()
    ls = AR.least_squares(x, p)
    ms_ls = _ms(t1)
    best, aic = AR.choose_order(x, 72)
    return _clean({"yw": yw.phi, "ls": ls.phi, "sd_yw": math.sqrt(yw.sigma2), "sd_ls": math.sqrt(ls.sigma2),
                   "gap": float(np.max(np.abs(yw.phi - ls.phi))), "n": len(x), "best_p": best, "aic": aic - aic.min(),
                   "ms_yw": ms_yw, "ms_ls": ms_ls, "ms": _ms(t0)})


def _day_out(s, T, tg, f):
    return {"T": T, "hours": s.hour[tg], "actual": np.round(s.demand[tg]), "fpl": np.round(s.fpl[tg]),
            "mean": f["mean"], "lo80": f["lo"][0.8], "hi80": f["hi"][0.8], "lo95": f["lo"][0.95], "hi95": f["hi"][0.95]}


def holt_winters(day: int, seasonal: str = "mul", m: int = 168, day_ahead: bool = True, weeks: int = 8):
    """Fit Holt–Winters on the weeks before the issue time and forecast the next day."""
    t0 = time.perf_counter()
    s = _series()
    T, tg = _issue(day)
    y = s.demand[T - weeks * 168 : T]
    fit = HW.fit(y, m, seasonal, horizons=MD.DAY_AHEAD if day_ahead else None)
    h = int(tg[-1] - T + 1)
    f = HW.forecast(fit, h, (0.8, 0.95), n_paths=1500, rng=np.random.default_rng(day), empirical=day_ahead)
    i = tg - T
    f = {"mean": f["mean"][i], "lo": {a: f["lo"][a][i] for a in (0.8, 0.95)}, "hi": {a: f["hi"][a][i] for a in (0.8, 0.95)}}
    past = np.arange(T - 3 * 24, T)
    return _clean({**fit.params(), "nfev": fit.nfev, "criterion": fit.criterion,
                   "one_step_rmse": float(np.sqrt(np.mean(fit.resid[m:] ** 2))),
                   "day_ahead_rmse": float(np.sqrt(np.nanmean(fit.herr**2))) if fit.herr is not None else None,
                   "day": _day_out(s, T, tg, f), "past": np.round(s.demand[past]), "past_hour": s.hour[past],
                   "ms": _ms(t0)})


def hw_surface(day: int, seasonal: str = "mul", m: int = 168, day_ahead: bool = True, weeks: int = 8, n: int = 13):
    """Root-mean-square error over a grid of α and γ (β* and φ held at their fitted values)."""
    t0 = time.perf_counter()
    s = _series()
    T, _ = _issue(day)
    y = s.demand[T - weeks * 168 : T]
    fit = HW.fit(y, m, seasonal, horizons=MD.DAY_AHEAD if day_ahead else None)
    l0, b0, s0 = HW.initial_states(y, m, seasonal)
    alphas = np.linspace(0.02, 0.98, n)
    grid = np.full((n, n), np.nan)
    hs = list(MD.DAY_AHEAD) if day_ahead else [1]
    for i, a in enumerate(alphas):
        for j, gf in enumerate(np.linspace(0.02, 0.98, n)):
            g = (1 - a) * gf
            E = HW.horizon_errors(y, m, seasonal, a, a * fit.beta_star, g, fit.phi, True, l0, b0, s0, hs, m)
            grid[i, j] = math.sqrt(float(np.nanmean(E**2)))
    return _clean({"alpha": alphas, "gamma_share": np.linspace(0.02, 0.98, n), "rmse": grid,
                   "fit_alpha": fit.alpha, "fit_gamma_share": fit.gamma / (1 - fit.alpha) if fit.alpha < 1 else 0.0,
                   "ms": _ms(t0)})


def sarima(day: int, p: int = 2, q: int = 1, Q: int = 1, weeks: int = 4):
    """Seasonal ARIMA(p,0,q)(0,1,Q)[24] on log demand by exact Kalman likelihood, then the next day's forecast."""
    t0 = time.perf_counter()
    s = _series()
    T, tg = _issue(day)
    y = np.log(s.demand[T - weeks * 168 : T])
    order = M.Order(p, 0, q, 0, 1, Q, 24)
    fit = M.fit(y, order)
    ms_fit = _ms(t0)
    h = int(tg[-1] - T + 1)
    f = M.forecast(fit, y, h)
    i = tg - T
    f = {"mean": np.exp(f["mean"][i]), "lo": {a: np.exp(f["lo"][a][i]) for a in (0.8, 0.95)},
         "hi": {a: np.exp(f["hi"][a][i]) for a in (0.8, 0.95)}}
    inn = fit.innovations()
    lb = A.ljung_box(inn, 48, dof=order.nparams)
    past = np.arange(T - 3 * 24, T)
    return _clean({"label": order.label(), "loglik": fit.loglik, "aic": fit.aic, "sigma": math.sqrt(fit.sigma2),
                   "phi": fit.phi[:p], "theta": fit.theta[:q], "Theta": [fit.theta[24 * k - 1] for k in range(1, Q + 1)],
                   "nfev": fit.nfev, "lb_q": lb[0], "lb_p": lb[1], "inn_acf": A.acf(inn, 72),
                   "F": fit.filt.F[:200], "day": _day_out(s, T, tg, f), "past": np.round(s.demand[past]),
                   "past_hour": s.hour[past], "ms_fit": ms_fit, "ms": _ms(t0)})


def dispatch(fn: str, args: str) -> str:
    kwargs = json.loads(args) if args else {}
    return json.dumps(globals()[fn](**kwargs), allow_nan=False)
