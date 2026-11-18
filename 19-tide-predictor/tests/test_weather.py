import numpy as np
import pytest

from tides.flood import FloodLevels, classify, score_alerts, upcoming_alerts
from tides.harmonic import TideModel
from tides.weather import SurgeModel, ewma, wind_components

rng = np.random.default_rng(1)


def test_wind_from_the_south_blows_north():
    east, north = wind_components(np.array([10.0, 10.0]), np.array([180.0, 270.0]))
    np.testing.assert_allclose(east, [0.0, 10.0], atol=1e-12)
    np.testing.assert_allclose(north, [10.0, 0.0], atol=1e-12)


def test_ewma_step_response_reaches_63_percent_after_one_time_constant():
    x = np.ones(200)
    y = ewma(x, tau=24.0)
    assert y[23] == pytest.approx(1 - np.exp(-1), abs=1e-9)
    assert y[-1] == pytest.approx(1.0, abs=1e-3)


def test_ewma_holds_its_state_through_gaps():
    x = np.ones(60)
    x[20:30] = np.nan
    y = ewma(x, tau=10.0)
    assert np.isfinite(y).all()
    assert y[29] == pytest.approx(y[19])


def synthetic_weather(n=24 * 200):
    speed = np.abs(8 + 4 * np.sin(np.arange(n) / 50) + rng.normal(0, 2, n))
    direction = (120 + 60 * np.sin(np.arange(n) / 90) + rng.normal(0, 20, n)) % 360
    pressure = 1015 + 6 * np.sin(np.arange(n) / 70) + rng.normal(0, 1, n)
    return speed, direction, pressure


def test_fit_recovers_an_inverse_barometer_and_wind_setup():
    speed, direction, pressure = synthetic_weather()
    truth = SurgeModel(coefficients=None)
    x = truth.features(speed, direction, pressure)
    beta = np.zeros(x.shape[1])
    names = truth.feature_names()
    beta[names.index("pressure")] = -0.01  # metres per hPa
    beta[names.index("north stress 24 h")] = 0.002
    residual = x @ beta + rng.normal(0, 0.005, len(speed))
    model = SurgeModel.fit(residual, speed, direction, pressure)
    assert model.coefficient("pressure") == pytest.approx(-0.01, abs=5e-4)
    assert model.coefficient("north stress 24 h") == pytest.approx(0.002, abs=2e-4)
    assert model.explained > 0.9


def test_steady_state_matches_a_long_constant_forcing():
    speed, direction, pressure = synthetic_weather()
    model = SurgeModel.fit(rng.normal(0, 0.05, len(speed)) + 0.002 * speed**2, speed, direction, pressure)
    n = 24 * 30
    series = model.predict(np.full(n, 15.0), np.full(n, 200.0), np.full(n, 1000.0))
    assert model.steady_state(15.0, 200.0, 1000.0, hours=n) == pytest.approx(series[-1], abs=1e-9)
    assert model.steady_state(15.0, 200.0, 1000.0, hours=6) != pytest.approx(series[-1], abs=1e-4)


DATUMS = {"STND": 0.0, "MLLW": 1.39, "MHHW": 1.941}
RAW = {"nws_minor": 2.276, "nws_moderate": 2.429, "nws_major": 2.581, "nos_minor": 2.463}


def test_flood_levels_are_converted_from_station_datum_to_mllw():
    levels = FloodLevels.from_noaa(RAW, DATUMS)
    assert levels.minor == pytest.approx(0.886)
    assert levels.moderate == pytest.approx(1.039)
    assert levels.major == pytest.approx(1.191)


def test_classify_names_the_worst_threshold_crossed():
    levels = FloodLevels.from_noaa(RAW, DATUMS)
    assert [classify(h, levels) for h in (0.5, 0.80, 0.9, 1.1, 1.3)] == [
        "none", "near", "minor", "moderate", "major",
    ]


def test_upcoming_alerts_flag_high_tides_pushed_over_by_surge():
    levels = FloodLevels(minor=0.886, moderate=1.039, major=1.191)
    tide = TideModel.from_constants(z0=0.45, constants={"S2": (0.30, 0.0)})  # S2 has no node factor: highs at exactly 0.75 m
    start = 473352.0
    calm = upcoming_alerts(tide, start, 48, levels, surge=0.0)
    assert {a["level"] for a in calm} == {"none"}
    stormy = upcoming_alerts(tide, start, 48, levels, surge=0.2)
    assert {a["level"] for a in stormy} == {"minor"}
    assert all(a["height"] == pytest.approx(0.95, abs=1e-3) for a in stormy)


def test_alert_scoring_counts_hits_misses_and_false_alarms_by_day():
    hours = np.arange(0.0, 24 * 5)
    observed = np.zeros_like(hours)
    predicted = np.zeros_like(hours)
    observed[10] = predicted[12] = 1.0  # day 0: hit
    observed[30] = 1.0  # day 1: miss
    predicted[80] = 1.0  # day 3: false alarm
    score = score_alerts(hours, observed, predicted, threshold=0.5)
    assert (score["hits"], score["misses"], score["false_alarms"]) == (1, 1, 1)
    assert score["probability_of_detection"] == pytest.approx(0.5)


def test_persistence_uses_only_the_window_before_each_day():
    from tides.flood import daily_persistence

    hours = np.arange(0.0, 24 * 3)
    residual = np.r_[np.full(24, 0.1), np.full(24, 0.3), np.full(24, 9.0)]
    residual[30] = np.nan
    out = daily_persistence(hours, residual, window=24)
    np.testing.assert_allclose(out[:24], 0.0)  # nothing known before the first day
    np.testing.assert_allclose(out[24:48], 0.1)
    np.testing.assert_allclose(out[48:], 0.3)  # day 3's own 9.0 is never peeked at
