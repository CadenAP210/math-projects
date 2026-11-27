"""The forecasters compared in the walk-forward test, behind one interface.

Every model answers the same question: standing at index T (the first hour not yet seen, so data runs to T − 1),
forecast the hours `targets` (indices ≥ T), with central 80% and 95% intervals. A model may re-estimate its
parameters only from data before T; between re-estimations it keeps its parameters and just runs its filter
forward over the new data, which is how such models are used in practice.

    model.forecast(series, T, targets) -> {"mean": array, "lo": {0.8: array, 0.95: array}, "hi": {...}}
"""

from __future__ import annotations

import math

import numpy as np

from . import arima as M
from . import calendar as C
from . import gbm as G
from . import holtwinters as HW

LEVELS = (0.80, 0.95)
Z = {0.80: 1.2815515655446004, 0.95: 1.959963984540054}


def _normal(mean, sd):
    return {"mean": mean, "lo": {a: mean - Z[a] * sd for a in LEVELS}, "hi": {a: mean + Z[a] * sd for a in LEVELS}}


class SeasonalNaive:
    """Same hour one season back (m = 24: the latest day already seen at that hour; m = 168: last week).

    Intervals use the spread of this rule's own past errors at the same lag, from the last eight weeks.
    """

    def __init__(self, m: int):
        self.m = m
        self.name = "Same hour yesterday" if m == 24 else "Same hour last week"
        self.key = f"snaive{m}"

    def forecast(self, s, T, targets):
        y = s.demand
        h = targets - T + 1
        k = np.ceil(h / self.m).astype(int)
        mean = y[targets - k * self.m]
        lo_t = max(T - 8 * 168, self.m * int(k.max()))
        out = {"mean": mean, "lo": {}, "hi": {}}
        out["lo"] = {a: np.empty(len(targets)) for a in LEVELS}
        out["hi"] = {a: np.empty(len(targets)) for a in LEVELS}
        for kk in np.unique(k):
            past = np.arange(lo_t, T)
            err = y[past] - y[past - kk * self.m]
            sel = k == kk
            for a in LEVELS:
                out["lo"][a][sel] = mean[sel] + np.quantile(err, (1 - a) / 2)
                out["hi"][a][sel] = mean[sel] + np.quantile(err, (1 + a) / 2)
        return out


DAY_AHEAD = range(16, 40)  # lead times of a 09:00 forecast for the next day


class HoltWinters:
    """Damped-trend Holt–Winters. `day_ahead=False` is the textbook fit (one-step errors, model-based intervals);
    `day_ahead=True` fits the weights to the 16–39 hour errors and takes intervals from those same errors."""

    def __init__(self, m: int, seasonal: str, window_weeks: int, refit_days: int = 7, day_ahead: bool = False):
        self.m, self.seasonal, self.window = m, seasonal, window_weeks * 168
        self.refit_days, self.day_ahead = refit_days, day_ahead
        self.model: HW.HWFit | None = None
        self.fitted_at = -10**9
        kind = "additive" if seasonal == "add" else "multiplicative"
        self.name = f"Holt–Winters {kind}, {'daily' if m == 24 else 'weekly'} season" + (
            ", fitted to day-ahead error" if day_ahead else "")
        self.key = f"hw_{seasonal}{m}" + ("_da" if day_ahead else "")

    def forecast(self, s, T, targets):
        y = s.demand[T - self.window : T]
        if T - self.fitted_at >= 24 * self.refit_days or self.model is None:
            self.model = HW.fit(y, self.m, self.seasonal, trend=True, damped=True,
                                horizons=DAY_AHEAD if self.day_ahead else None)
            self.fitted_at = T
        else:
            self.model = HW.refilter(self.model, y)
        h = int(targets.max() - T + 1)
        f = HW.forecast(self.model, h, LEVELS, n_paths=2000, rng=np.random.default_rng(T), empirical=self.day_ahead)
        i = targets - T
        return {"mean": f["mean"][i], "lo": {a: f["lo"][a][i] for a in LEVELS}, "hi": {a: f["hi"][a][i] for a in LEVELS}}


class SARIMA:
    """Seasonal ARIMA on log demand over a short window; seasonal differencing at 24 hours."""

    def __init__(self, order: M.Order, window_weeks: int = 4, refit_days: int = 7):
        self.order, self.window, self.refit_days = order, window_weeks * 168, refit_days
        self.model = None
        self.fitted_at = -10**9
        self.name = f"Seasonal {order.label()}"
        self.key = "sarima"

    def forecast(self, s, T, targets):
        y = np.log(s.demand[T - self.window : T])
        if T - self.fitted_at >= 24 * self.refit_days or self.model is None:
            start = None if self.model is None else self.model.u
            self.model = M.fit(y, self.order, start=start)
            self.fitted_at = T
        else:
            self.model = M.refilter(self.model, y)
        h = int(targets.max() - T + 1)
        f = M.forecast(self.model, y, h, levels=LEVELS)
        i = targets - T
        return {"mean": np.exp(f["mean"][i]), "lo": {a: np.exp(f["lo"][a][i]) for a in LEVELS},
                "hi": {a: np.exp(f["hi"][a][i]) for a in LEVELS}}


def harmonic_design(s, idx: np.ndarray, K_day: int = 6, K_wkend: int = 3, K_year: int = 2, K_heat: int = 2) -> np.ndarray:
    """Regressors for dynamic harmonic regression, all known when the forecast is made.

    Daily shape (Fourier in local hour) plus a separate weekend shape, weekday dummies, a slow annual cycle,
    cooling and heating degrees from the day-earlier temperature forecast, cooling degrees times the daily shape
    (air conditioning load peaks in the afternoon), and a holiday flag.
    """
    hour = s.hour[idx].astype(float)
    weekend = (s.dow[idx] >= 5).astype(float)
    tf = s.temp_fc[idx]
    cool = np.maximum(tf - 18.0, 0.0)
    heat = np.maximum(15.0 - tf, 0.0)
    day = C.fourier(hour, 24, K_day)
    cols = [
        day,
        weekend[:, None] * C.fourier(hour, 24, K_wkend),
        np.column_stack([(s.dow[idx] == d).astype(float) for d in range(1, 7)]),
        C.fourier(s.doy[idx].astype(float), 365.25, K_year),
        np.column_stack([cool, cool**2 / 10, heat]),
        cool[:, None] * day[:, : 2 * K_heat],
        s.holiday[idx].astype(float)[:, None],
    ]
    return np.hstack(cols)


class HarmonicRegression:
    """Log demand = Fourier terms for the daily and weekly cycles + temperature terms + ARMA errors.

    The errors are AR(2) × seasonal AR(1) at 24 hours with an MA(1) term, all fitted together by the Kalman
    likelihood with the regression coefficients concentrated out (GLS).
    """

    def __init__(self, order: M.Order | None = None, window_weeks: int = 26, refit_days: int = 28):
        self.order = order or M.Order(2, 0, 1, 1, 0, 0, 24)
        self.window, self.refit_days = window_weeks * 168, refit_days
        self.model = None
        self.fitted_at = -10**9
        self.name = "Harmonic regression with ARMA errors"
        self.key = "dhr"

    def forecast(self, s, T, targets):
        idx = np.arange(T - self.window, T)
        y = np.log(s.demand[idx])
        X = harmonic_design(s, idx)
        if T - self.fitted_at >= 24 * self.refit_days or self.model is None:
            start = None if self.model is None else self.model.u
            self.model = M.fit(y, self.order, X=X, start=start)
            self.fitted_at = T
        else:
            self.model = M.refilter(self.model, y, X=X)
        h = int(targets.max() - T + 1)
        fut = np.arange(T, T + h)
        f = M.forecast(self.model, y, h, X=X, Xf=harmonic_design(s, fut), levels=LEVELS)
        i = targets - T
        return {"mean": np.exp(f["mean"][i]), "lo": {a: np.exp(f["lo"][a][i]) for a in LEVELS},
                "hi": {a: np.exp(f["hi"][a][i]) for a in LEVELS}}


# ---------------------------------------------------------------- gradient boosting
FEATURES = ["hour", "weekday", "day of year (sin)", "day of year (cos)", "holiday", "horizon",
            "temp forecast", "day's mean temp forecast", "day's max temp forecast", "temp forecast change vs day before",
            "demand same hour last week", "demand same hour 2 days back", "latest demand", "mean demand last 24 h",
            "latest demand vs a week before"]


def gbm_rows(s, T: int, targets: np.ndarray) -> np.ndarray:
    y, tf = s.demand, s.temp_fc
    day = s.date[targets]
    n = len(targets)
    # target-day temperature summary, from the forecast only
    dmean = np.array([tf[targets][day == d].mean() for d in day])
    dmax = np.array([tf[targets][day == d].max() for d in day])
    doy = s.doy[targets].astype(float)
    return np.column_stack([
        s.hour[targets], s.dow[targets], np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
        s.holiday[targets], targets - T + 1,
        tf[targets], dmean, dmax, tf[targets] - tf[targets - 24],
        y[targets - 168], y[targets - 48], np.full(n, y[T - 1]), np.full(n, y[T - 24 : T].mean()),
        np.full(n, y[T - 1] - y[T - 1 - 168]),
    ])


class Boosted:
    """Gradient-boosted trees on calendar, temperature-forecast and lagged-demand features.

    Point forecasts from squared loss; the interval ends from four more models fitted to the 2.5, 10, 90 and
    97.5 percent quantiles. Training rows are built exactly like test rows, one batch per past issue day.
    """

    def __init__(self, origins_fn, refit_days: int = 28, n_trees: int = 300):
        self.origins_fn = origins_fn  # T → list of (T, targets) for all earlier issue days
        self.refit_days, self.n_trees = refit_days, n_trees
        self.models: dict | None = None
        self.fitted_at = -10**9
        self.name = "Gradient-boosted trees"
        self.key = "gbm"

    def _train(self, s, T):
        Xs, ys = [], []
        for T0, tg in self.origins_fn(T):
            Xs.append(gbm_rows(s, T0, tg))
            ys.append(s.demand[tg])
        X, y = np.vstack(Xs), np.concatenate(ys)
        common = dict(n_trees=self.n_trees, learning_rate=0.05, max_depth=6, min_leaf=40, subsample=0.8)
        self.models = {"mean": G.GBM(**common).fit(X, y)}
        for q in (0.025, 0.10, 0.90, 0.975):
            self.models[q] = G.GBM(loss="quantile", tau=q, seed=int(q * 1000), **common).fit(X, y)

    def forecast(self, s, T, targets):
        if T - self.fitted_at >= 24 * self.refit_days or self.models is None:
            self._train(s, T)
            self.fitted_at = T
        X = gbm_rows(s, T, targets)
        p = {k: m.predict(X) for k, m in self.models.items()}
        lo80, hi80 = np.minimum(p[0.10], p[0.90]), np.maximum(p[0.10], p[0.90])
        lo95, hi95 = np.minimum(p[0.025], lo80), np.maximum(p[0.975], hi80)
        return {"mean": p["mean"], "lo": {0.80: lo80, 0.95: lo95}, "hi": {0.80: hi80, 0.95: hi95}}


class UtilityForecast:
    """FPL's own published day-ahead forecast, as a benchmark (no intervals are published)."""

    name = "FPL's own day-ahead forecast"
    key = "fpl"

    def forecast(self, s, T, targets):
        m = s.fpl[targets]
        nan = np.full(len(targets), np.nan)
        return {"mean": m, "lo": {a: nan for a in LEVELS}, "hi": {a: nan for a in LEVELS}}


def issue_points(s, first_date: int, last_date: int, issue_hour: int = 9) -> list[tuple[int, np.ndarray]]:
    """(T, targets) for each issue day D in [first_date, last_date]: T is the index of D's 09:00 local hour,
    targets are all hours of local day D + 1 (23 or 25 of them on clock-change days)."""
    out = []
    starts = np.nonzero((s.hour == issue_hour) & (s.date >= first_date) & (s.date <= last_date))[0]
    for T in starts:
        tg = np.nonzero(s.date == s.date[T] + 1)[0]
        if len(tg) and tg[-1] < len(s):
            out.append((int(T), tg))
    return out
