import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

from sunplan import irradiance as irr
from sunplan import solarpos

UTC = dt.timezone.utc
REF = json.loads((Path(__file__).parent / "noaa_reference.json").read_text())


@pytest.mark.parametrize("place", sorted({c["place"] for c in REF}))
def test_matches_noaa_calculator(place):
    cs = [c for c in REF if c["place"] == place]
    p = solarpos.position([c["unix"] for c in cs], cs[0]["lat"], cs[0]["lon"])
    el = np.array([c["elevation"] for c in cs])
    assert np.abs(p["elevation"] - el).max() < 1e-8
    up = el > 0
    da = (p["azimuth"] - np.array([c["azimuth"] for c in cs]) + 180) % 360 - 180
    assert np.abs(da[up]).max() < 1e-7
    assert np.abs(p["eot"] - [c["eot"] for c in cs]).max() < 1e-8
    assert np.abs(p["declination"] - [c["declination"] for c in cs]).max() < 1e-8


def test_sunrise_noon_sunset_match_noaa_within_a_minute():
    worst = 0.0
    for c in REF[::5]:
        d = dt.datetime.fromtimestamp(c["unix"], UTC)
        ev = solarpos.day_events(d.year, d.month, d.day, c["lat"], c["lon"])
        for k in ("noon", "sunrise", "sunset"):
            v = c[f"{k}_utc_min"]
            if v is not None and np.isfinite(ev[k]):
                worst = max(worst, abs((ev[k] - v + 720) % 1440 - 720))
    assert worst < 1.0


def test_meeus_examples():
    # Meeus, Astronomical Algorithms, example 25.a: 1992 October 13.0 TD, apparent declination −7°47′ (−7.78507°).
    jd = solarpos.julian_day_from_date(1992, 10, 13.0)
    assert jd == 2448908.5
    s = solarpos.sun_terms(jd)
    assert abs(s["declination"] - (-7.78507)) < 0.001
    assert abs(s["distance"] - 0.99766) < 2e-5
    # Example 28.a: equation of time on the same date is +13m 42.6s (with the full theory; this series is good
    # to a few seconds).
    assert abs(s["eot"] - (13 + 42.6 / 60)) < 0.1


def test_spa_paper_example():
    # Reda and Andreas (2004), NREL's SPA: 17 October 2003 12:30:30 MST (UTC−7) at 39.742476 N 105.1786 W:
    # topocentric zenith 50.11162°, azimuth 194.34024°. The low-precision theory gets within 0.02°.
    t = dt.datetime(2003, 10, 17, 19, 30, 30, tzinfo=UTC).timestamp()
    p = solarpos.position([t], 39.742476, -105.1786)
    assert abs(p["zenith"][0] - 50.11162) < 0.02
    assert abs(p["azimuth"][0] - 194.34024) < 0.02


def test_solar_noon_in_miami_is_late_on_the_clock():
    # Solar noon: about 12:05–12:35 EST in winter and 13:05–13:31 EDT in summer at 80.33° W.
    ev = solarpos.day_events(2026, 2, 11, 25.75, -80.33)  # equation of time near its minimum, −14.2 min
    assert 12 * 60 + 33 < ev["noon"] - 5 * 60 < 12 * 60 + 37
    ev = solarpos.day_events(2026, 11, 3, 25.75, -80.33)  # near its maximum, +16.4 min, still EDT
    assert 13 * 60 + 3 < ev["noon"] - 4 * 60 < 13 * 60 + 7


def test_refraction():
    assert abs(solarpos.refraction(0.0) - 1735 / 3600) < 1e-12
    assert solarpos.refraction(89.0) == 0.0
    assert 0.015 < float(solarpos.refraction(45.0)) * 60 < 0.017 * 60


def test_incidence_and_rb():
    # A panel facing the sun directly sees cos θ = 1; a horizontal panel sees cos Z.
    assert abs(irr.cos_incidence(30, 200, 30, 200) - 1.0) < 1e-12
    assert abs(irr.cos_incidence(40, 123, 0, 180) - np.cos(np.radians(40))) < 1e-12
    t0 = dt.datetime(2026, 6, 21, 17, tzinfo=UTC).timestamp()
    g = irr.hourly_geometry([t0], 25.75, -80.33, 0.0, 180.0)
    assert abs(g["rb"][0, 0] - 1.0) < 1e-12


def test_transposition_reduces_to_horizontal_and_sums():
    t = dt.datetime(2026, 3, 1, 12, tzinfo=UTC).timestamp() + 3600 * np.arange(24)
    g = irr.hourly_geometry(t, 25.75, -80.33, 0.0, 180.0)
    ghi = np.full(24, 500.0) * (g["cosz"] > 0)
    dhi = 0.3 * ghi
    dni = np.where(g["cosz"] > 0, 700.0, 0.0)
    for m in ("isotropic", "haydavies", "reindl"):
        p = irr.poa(ghi, dni, dhi, g, 0.0, m)
        assert np.allclose(p["total"][:, 0], ghi)


def test_bird_clear_sky_is_sensible():
    b = irr.bird_clear_sky(np.array([0.0, 30.0, 60.0, 89.0, 95.0]), 1.0)
    assert 850 < b["dni"][0] < 1000
    assert 950 < b["ghi"][0] < 1150
    assert np.all(np.diff(b["ghi"][:4]) < 0)
    assert b["ghi"][4] == 0 and b["dni"][4] == 0
    assert np.all(b["dhi"][:4] > 0)


def test_iam():
    assert abs(irr.iam_martin_ruiz(0.0) - 1.0) < 1e-12
    assert irr.iam_martin_ruiz(90.0) < 1e-12
    f_sky, _ = irr.iam_diffuse(0.0)
    # Isotropic sky on a flat panel: Martin and Ruiz give about 0.94 for a_r = 0.16.
    assert 0.92 < f_sky < 0.96
