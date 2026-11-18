import numpy as np
import pytest

from tides.extrema import find_extrema
from tides.harmonic import TideModel
from tides.timeutil import parse_noaa_times


def test_single_constituent_extrema_fall_where_the_phase_says():
    # h = H cos(ωt + V0 − κ): highs where the argument is a multiple of 360°.
    model = TideModel.from_constants(z0=0.0, constants={"S2": (1.0, 90.0)})
    start = parse_noaa_times(["2024-01-01 00:00"])[0]
    events = find_extrema(model, start, start + 24.0)
    highs = [t - start for t, _, kind in events if kind == "H"]
    lows = [t - start for t, _, kind in events if kind == "L"]
    # S2 argument is 2T = 30°/h · t + 360° at midnight UT, so highs at t = 3 h and 15 h.
    np.testing.assert_allclose(highs, [3.0, 15.0], atol=1e-6)
    np.testing.assert_allclose(lows, [9.0, 21.0], atol=1e-6)
    assert all(h == pytest.approx(1.0) for _, h, kind in events if kind == "H")


def test_high_and_low_times_match_noaas_published_table(noaa_constants, msl_above_mllw, noaa_hilo):
    times, heights, kinds = noaa_hilo
    model = TideModel.from_constants(
        z0=msl_above_mllw,
        constants={n: (h, k) for n, (h, k, _) in noaa_constants.items()},
    )
    ours = find_extrema(model, times[0] - 1.0, times[-1] + 1.0)
    assert [k for _, _, k in ours] == kinds
    minutes = (np.array([t for t, _, _ in ours]) - times) * 60
    assert np.abs(minutes).max() <= 3.0  # NOAA rounds to the minute
    np.testing.assert_allclose([h for _, h, _ in ours], heights, atol=0.008)
