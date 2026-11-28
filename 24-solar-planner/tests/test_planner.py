import json
from pathlib import Path

import numpy as np
import pytest

from sunplan import dispatch as D
from sunplan import planner as P
from sunplan import pv as PV
from sunplan import tariff as T

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def house():
    return P.House()


def test_year_hours_follow_the_standard_time_calendar():
    assert len(P.year_hours(2018)) == 8760 and len(P.year_hours(2020)) == 8784
    f = T.local_fields(P.year_hours(2018)[:1])
    assert (f["month"][0], f["day"][0], f["hour"][0]) == (1, 1, 0)


def test_load_repeats_28_february_in_leap_years_and_stays_close_to_2018(house):
    a, b = house.load(2018, "critical"), house.load(2020, "critical")
    assert len(b) == 8784
    assert np.array_equal(b[59 * 24 : 60 * 24], b[58 * 24 : 59 * 24])
    # Only cooling is rescaled with the weather, so other years' totals stay within a few percent.
    for y in (2005, 2020, 2024):
        assert abs(house.load(y).sum() / house.load(2018).sum() - 1) < 0.08
    assert np.array_equal(house.load(2018, "critical"), a)


def test_cooling_fit_is_physical(house):
    assert 14.0 < house.t_bal < 22.0 and house.b_cool > 0


def test_annual_battery_bill_never_exceeds_solar_only(house):
    s = PV.System(dc_kw=8.0, ac_kw=7.6, tilt=20.0, azimuth=180.0)
    pv = house.solar(2018, s)["ac_kwh"]
    solo = P.annual(house, 2018, s, None, T.RTR1, pv_kwh=pv)["bill"]
    both = P.annual(house, 2018, s, D.Battery(wear_per_kwh=0.0), T.RTR1, pv_kwh=pv)["bill"]
    none = P.annual(house, 2018, None, None, T.RS1)["bill"]
    assert both <= solo + 1e-6 < none


def test_bridge_endpoints_return_json():
    if not (ROOT / "data/web/metrics.json").exists():
        pytest.skip("run scripts/analyze.py first")
    import importlib.util

    # Load by path: project 15 (on sys.path for its LP solver) has a web package of its own.
    spec = importlib.util.spec_from_file_location("bridge24", ROOT / "web/bridge.py")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    out = json.loads(bridge.dispatch("sun_at", json.dumps({"lat": 25.75, "lon": -80.33, "date": "2026-06-21", "minute": 810})))
    assert out["utc_offset"] == -4 and out["elevation"] > 85
    assert 13 * 60 < out["noon_local"] < 13 * 60 + 40
    m = json.loads(bridge.dispatch("month_dispatch", json.dumps({"year": 2018, "month": 7})))
    assert m["lp"]["status"] == "optimal" and len(m["soc"]) == 31 * 24
    assert m["bills"]["solar_battery"] <= m["bills"]["solar_only"] + 1e-6
    o = json.loads(bridge.dispatch("outage", json.dumps({"battery_kwh": 13.5, "step_days": 15})))
    assert 0 <= o["full"] <= 1 and len(o["irma"]["soc"]) == 7 * 24


def test_degenerate_real_month_still_solves(house):
    # April 2024, 4 kW and a 27 kWh battery with exports paid 3¢: μ underflows while the primal residual is
    # still just above the strict tolerance. The solver has to keep its best iterate instead of drifting.
    u = P.year_hours(2024)
    m = T.local_fields(u)["month"] == 4
    pv = house.solar(2024, PV.System(dc_kw=4.0, ac_kw=3.8, tilt=20.0, azimuth=180.0))["ac_kwh"][m]
    lp = D.build_month(pv, house.load(2024)[m], T.on_peak(u[m]), D.Battery(capacity_kwh=27.0, power_kw=10.0), T.NET_BILLING)
    r = D.ipm(lp)
    assert r.status == "optimal"
    assert abs(r.objective - D.solve_highs(lp).objective) < 1e-5
    assert np.abs(lp.matvec(r.x) - lp.b).max() < 1e-4
