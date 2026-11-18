import numpy as np
import pytest

from tides.astro import CONSTITUENTS, equilibrium
from tides.timeutil import parse_noaa_times


def test_every_noaa_constituent_we_model_has_noaas_speed(noaa_constants):
    # Speeds are derived from each constituent's Doodson-style argument, so a wrong
    # coefficient anywhere shows up as a wrong speed. NOAA rounds the fast overtides
    # (M3, M6, M8) to five decimals, hence 1e-5 rather than 1e-6.
    for name, c in CONSTITUENTS.items():
        assert c.speed == pytest.approx(noaa_constants[name][2], abs=1e-5), name


def test_models_every_constituent_noaa_publishes(noaa_constants):
    assert set(noaa_constants) == set(CONSTITUENTS)


def test_argument_advances_at_the_constituent_speed():
    t = parse_noaa_times(["2024-03-01 00:00"])
    names = ["M2", "K1", "O1", "S2", "SA"]
    vu0, _ = equilibrium(names, t)
    vu1, _ = equilibrium(names, t + 1.0)
    step = (vu1 - vu0)[0] % 360
    # NOAA's convention holds u fixed within a calendar year, so the step is exactly the speed.
    np.testing.assert_allclose(step, [CONSTITUENTS[n].speed for n in names], atol=1e-4)


def test_nodal_factors_stay_in_their_known_ranges():
    # One full 18.61-year nodal cycle, sampled monthly.
    t = parse_noaa_times(["2000-01-01 00:00"]) + np.arange(0, 18.61 * 8766, 730.0)
    _, f = equilibrium(["M2", "K1", "O1", "S2"], t, nodal="continuous")
    m2, k1, o1, s2 = f.T
    assert 0.96 < m2.min() and m2.max() < 1.04
    assert 0.88 < k1.min() and k1.max() < 1.12
    assert 0.80 < o1.min() and o1.max() < 1.19
    np.testing.assert_array_equal(s2, 1.0)


def test_yearly_and_continuous_nodal_corrections_differ_by_under_two_degrees():
    t = parse_noaa_times(["2024-01-01 00:00"]) + np.arange(0, 8784, 24.0)
    yearly, _ = equilibrium(["K1", "O1", "M2"], t, nodal="yearly")
    continuous, _ = equilibrium(["K1", "O1", "M2"], t, nodal="continuous")
    gap = (yearly - continuous + 180) % 360 - 180
    assert 0.1 < np.abs(gap).max() < 2.0
