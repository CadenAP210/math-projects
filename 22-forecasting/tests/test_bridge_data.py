import datetime as dt
import json

import numpy as np
import pytest

from fcast import data
from fcast import models as MD
from web import bridge


@pytest.fixture(scope="module")
def series():
    return data.load()


def call(fn, **kw):
    """Through dispatch, as the page does, so results must survive strict JSON."""
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


DAY = dt.date(2026, 8, 16).toordinal()


def test_series_is_hourly_and_clean(series):
    assert len(series) == 42960
    assert np.all(np.isfinite(series.demand)) and series.demand.min() > 5000
    # the February 2026 cold snap is real demand and must survive the glitch filter
    i = series.utc.index("2026-02-02T10")
    assert series.demand[i] == series.raw[i] > 24000


def test_repair_catches_glitches_but_not_ramps():
    y = 10000 + 3000 * np.sin(np.arange(24 * 30) * 2 * np.pi / 24)
    raw = y.copy()
    raw[300] = 60000          # one-hour spike
    raw[400:403] = 200        # three-hour dropout
    ramp = np.array([1.1, 1.2, 1.3, 1.42, 1.55, 1.6, 1.55, 1.42, 1.3, 1.2, 1.1])
    raw[500:511] = y[500:511] * ramp  # a cold snap: far from last week, but smooth, so kept
    fixed, idx = data.repair(raw)
    assert 300 in idx and set(range(400, 403)) <= set(idx)
    assert not set(range(500, 511)) & set(idx)
    assert fixed[300] == pytest.approx(y[300 - 168])


def test_issue_points_use_only_the_past(series):
    pts = MD.issue_points(series, DAY, DAY + 3)
    for T, tg in pts:
        assert series.hour[T] == 9
        assert tg.min() - T >= 15 and tg.max() - T <= 39
        assert np.all(series.date[tg] == series.date[T] + 1)


def test_models_do_not_peek(series):
    """Scrambling everything from the issue time on must not change a forecast."""
    T, tg = MD.issue_points(series, DAY, DAY)[0]
    saved = series.demand.copy()
    model = MD.HoltWinters(168, "mul", 8, day_ahead=True)
    before = model.forecast(series, T, tg)["mean"].copy()
    try:
        series.demand[T:] = series.demand[T:] * 1.7 + 999
        model2 = MD.HoltWinters(168, "mul", 8, day_ahead=True)
        after = model2.forecast(series, T, tg)["mean"]
    finally:
        series.demand[:] = saved
    np.testing.assert_allclose(before, after)


def test_warm_and_window():
    w = call("warm")
    assert w["hours"] == 42960
    d = call("window", end=DAY, days=14)
    assert len(d["demand"]) in (335, 336, 337)


def test_correlogram_differencing_makes_it_stationary():
    raw = call("correlogram", end=DAY)
    diff = call("correlogram", end=DAY, lag24=True, lag1=True)
    assert raw["kpss"] > raw["kpss_crit"]
    assert diff["kpss"] < diff["kpss_crit"] and diff["adf"] < diff["adf_crit"]


def test_ar_fit_two_ways_agree():
    d = call("ar_fit", end=DAY, p=26)
    assert d["gap"] < 0.02
    assert len(d["yw"]) == 26


def test_holt_winters_and_sarima_forecast_the_next_day():
    for d in (call("holt_winters", day=DAY), call("sarima", day=DAY, p=1, q=0, Q=1)):
        day = d["day"]
        assert len(day["mean"]) == 24
        assert all(lo <= m <= hi for lo, m, hi in zip(day["lo80"], day["mean"], day["hi80"]))
        assert all(a <= b for a, b in zip(day["lo95"], day["lo80"]))


def test_recalibration_uses_only_finished_days():
    from fcast import evaluate as EV
    rng = np.random.default_rng(1)
    days = 40
    T = np.repeat(np.arange(days) * 24 + 9, 24)
    tg = T + np.tile(np.arange(15, 39), days)
    actual = 1000 + rng.normal(0, 50, tg.max() + 50)
    run = {"T": T, "target": tg, "mean": np.full(len(tg), 1000.0)}
    a = EV.recalibrate(run, actual)
    # changing what happened on and after day 30's issue time must not move day 30's range
    later = actual.copy()
    later[T[30 * 24] :] += 5000
    b = EV.recalibrate(run, later)
    day30 = slice(30 * 24, 31 * 24)
    np.testing.assert_allclose(a["lo80"][day30], b["lo80"][day30])
    assert np.all(np.isnan(a["lo80"][: 14 * 24]))  # not enough history yet
    ok = np.isfinite(a["lo80"])
    hit = (actual[tg] >= a["lo80"]) & (actual[tg] <= a["hi80"])
    assert 0.7 < hit[ok].mean() < 0.9
