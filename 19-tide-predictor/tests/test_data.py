import numpy as np

from tides.noaa import to_grid
from tides.surge import surge_events
from tides.timeutil import parse_noaa_times


def test_missing_and_blank_hours_become_nan_on_a_full_hourly_grid():
    rows = [
        {"t": "2023-01-01 00:00", "v": "1.0"},
        {"t": "2023-01-01 01:00", "v": ""},  # NOAA's way of saying "no reading"
        {"t": "2023-01-01 03:00", "v": "1.3"},
    ]
    hours, heights = to_grid(rows, 2023)
    assert len(hours) == 8760
    assert hours[0] == parse_noaa_times(["2023-01-01 00:00"])[0]
    np.testing.assert_array_equal(heights[:4], [1.0, np.nan, np.nan, 1.3])
    assert np.isnan(heights[4:]).all()


def test_leap_years_get_8784_hours():
    hours, _ = to_grid([], 2024)
    assert len(hours) == 8784


def test_surge_events_are_separate_peaks_above_the_threshold():
    t = np.arange(0.0, 24 * 40)
    residual = 0.01 * np.sin(t / 5.0)
    residual[100:130] += 0.5 * np.hanning(30)  # a surge peaking near hour 114
    residual[600:610] += 0.25 * np.hanning(10)
    residual[300] = np.nan
    events = surge_events(t, residual, threshold=0.15, min_separation=48)
    np.testing.assert_allclose([e["peak"] for e in events], [0.5, 0.25], atol=0.015)
    assert 112 <= events[0]["time"] <= 116
    assert events[0]["start"] < events[0]["time"] < events[0]["end"]


def test_negative_surges_are_reported_too():
    t = np.arange(0.0, 200)
    residual = np.zeros(200)
    residual[50:60] -= 0.3 * np.hanning(10)
    events = surge_events(t, residual, threshold=0.15)
    assert len(events) == 1 and events[0]["peak"] < -0.25
