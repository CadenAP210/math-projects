import numpy as np
import pytest

from tides.harmonic import TideModel, fit, rayleigh_select
from tides.timeutil import parse_noaa_times

START = parse_noaa_times(["2022-01-01 00:00"])[0]


def test_noaa_constants_through_our_astronomy_reproduce_noaa_predictions(noaa_constants, msl_above_mllw, noaa_hourly):
    # The decisive check on equilibrium arguments and nodal corrections: NOAA predicts
    # with these same constants, so any error in V, f or u shows up as a mismatch.
    t, official = noaa_hourly
    model = TideModel.from_constants(
        z0=msl_above_mllw,
        constants={n: (h, k) for n, (h, k, _) in noaa_constants.items()},
    )
    err = model.predict(t) - official
    # What remains is the rounding in the published table (1 mm amplitude, 0.1° phase).
    assert np.sqrt(np.mean(err**2)) < 0.0025  # metres
    assert np.abs(err).max() < 0.005


def test_fit_recovers_synthetic_constants_exactly():
    truth = {"M2": (0.6, 208.0), "S2": (0.15, 220.0), "K1": (0.37, 105.0), "O1": (0.23, 89.0), "N2": (0.12, 183.0)}
    t = START + np.arange(0, 24 * 120, 1.0)
    signal = TideModel.from_constants(z0=1.1, constants=truth).predict(t)
    model = fit(t, signal, list(truth))
    assert model.z0 == pytest.approx(1.1, abs=1e-10)
    for name, (h, k) in truth.items():
        assert model.amplitude[name] == pytest.approx(h, abs=1e-10)
        assert model.phase[name] == pytest.approx(k, abs=1e-8)
    assert model.rms < 1e-10


def test_fit_ignores_gaps_in_the_record():
    truth = {"M2": (0.5, 30.0), "K1": (0.2, 300.0)}
    t = START + np.arange(0, 24 * 60, 1.0)
    h = TideModel.from_constants(z0=0.0, constants=truth).predict(t)
    keep = np.ones(len(t), bool)
    keep[200:500] = False  # a 12-day outage
    h[~keep] = np.nan
    model = fit(t, h, list(truth))
    assert model.amplitude["M2"] == pytest.approx(0.5, abs=1e-10)
    assert model.n_obs == keep.sum()


def test_rayleigh_criterion_needs_a_full_year_to_split_sa_from_the_mean():
    one_year = 8760.0
    kept, dropped = rayleigh_select(["M2", "S2", "SA", "SSA"], one_year)
    assert "SA" in dict(dropped)  # 0.0410686°/h × 8760 h = 359.75°, just short of 360°
    kept, dropped = rayleigh_select(["M2", "S2", "SA", "SSA"], 2 * one_year)
    assert kept == ["M2", "S2", "SA", "SSA"] and dropped == []


def test_rayleigh_criterion_on_a_month_keeps_the_big_four():
    kept, dropped = rayleigh_select(["M2", "S2", "K1", "O1", "K2", "P1"], 24 * 30.0)
    assert kept == ["M2", "S2", "K1", "O1"]
    assert dict(dropped) == {"K2": "S2", "P1": "K1"}
