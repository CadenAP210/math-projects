import datetime as dt

import numpy as np

from sunplan import finance as F
from sunplan import outage as O
from sunplan import pv as PV
from sunplan import shading as S
from sunplan import tariff as T

UTC = dt.timezone.utc


# ---------------------------------------------------------------- tariff


def test_rs1_rates_add_up_from_the_rate_sheet():
    first = 7.865 + 0.148 + 0.052 + 0.345 + 0.995 + 2.893 - 0.040
    above = 8.865 + 0.148 + 0.052 + 0.345 + 0.995 + 3.893 - 0.040
    assert abs(T.RS1.tier1 * 100 - first) < 1e-9
    assert abs(T.RS1.tier2 * 100 - above) < 1e-9
    assert abs(T.RTR1.on_adder * 100 - (14.410 + 0.226)) < 1e-9
    assert abs(T.RTR1.off_adder * 100 - (-6.157 - 0.098)) < 1e-9


def test_on_peak_hours():
    def at(y, m, d, h, dst):
        return (dt.datetime(y, m, d, h, tzinfo=UTC) + dt.timedelta(hours=4 if dst else 5)).timestamp()

    # Wednesday 15 July 2026, EDT: noon to 9 p.m.
    assert [bool(T.on_peak([at(2026, 7, 15, h, True)])[0]) for h in (11, 12, 20, 21)] == [False, True, True, False]
    # Monday 5 January 2026, EST: 6–10 a.m. and 6–10 p.m.
    assert [bool(T.on_peak([at(2026, 1, 5, h, False)])[0]) for h in (5, 6, 9, 10, 18, 21, 22)] == [
        False, True, True, False, True, True, False]
    # Weekends and the listed holidays are off-peak.
    assert not T.on_peak([at(2026, 7, 18, 15, True)])[0]          # Saturday
    assert not T.on_peak([at(2026, 7, 4, 15, True)])[0]           # Independence Day (a Saturday anyway)
    assert not T.on_peak([at(2026, 9, 7, 15, True)])[0]           # Labor Day
    assert not T.on_peak([at(2026, 11, 26, 7, False)])[0]         # Thanksgiving
    assert T.on_peak([at(2026, 11, 27, 7, False)])[0]             # the day after is a normal weekday


def test_daylight_time_boundaries():
    a, b = T.dst_bounds_utc(2026)
    assert dt.datetime.fromtimestamp(a, UTC) == dt.datetime(2026, 3, 8, 7, tzinfo=UTC)
    assert dt.datetime.fromtimestamp(b, UTC) == dt.datetime(2026, 11, 1, 6, tzinfo=UTC)
    f = T.local_fields([a - 1, a, b - 1, b])
    assert list(f["hour"]) == [1, 3, 1, 1]


def test_local_fields_calendar():
    t = np.arange(dt.datetime(2024, 1, 1, 5, tzinfo=UTC).timestamp(), dt.datetime(2025, 1, 1, 5, tzinfo=UTC).timestamp(), 3600.0)
    f = T.local_fields(t)
    for i in range(0, len(t), 997):
        ref = dt.datetime.fromtimestamp(t[i], UTC) + dt.timedelta(hours=float(T.utc_offset_hours([t[i]])[0]))
        assert (f["year"][i], f["month"][i], f["day"][i], f["hour"][i], f["dow"][i]) == (
            ref.year, ref.month, ref.day, ref.hour, ref.weekday())


def test_tiered_bill():
    t = dt.datetime(2026, 4, 1, 4, tzinfo=UTC).timestamp() + 3600.0 * np.arange(720)
    imp = np.full(720, 1500.0 / 720)
    b = T.monthly_bill(imp, np.zeros(720), t, T.RS1)
    assert abs(b["total"][0] - (10.52 + 1000 * 0.12258 + 500 * 0.14258)) < 1e-9


# ---------------------------------------------------------------- PV model


def test_inverter_curve_and_clipping():
    assert abs(PV.inverter(7.6 / 0.96, 7.6) - 7.6) < 0.01   # full load: nominal efficiency
    assert PV.inverter(20.0, 7.6) == 7.6
    assert 0.90 < PV.inverter(0.79, 7.6) / 0.79 < 0.96        # 10% load
    assert PV.inverter(1e-6, 7.6) == 0.0


def test_cell_temperature():
    # 1000 W/m², 25 °C air, 1 m/s wind on an open rack: about 25 + 1000 e^(−3.56−0.075) + 3 ≈ 54 °C.
    tc = PV.cell_temperature(1000.0, 25.0, 1.0, "open_rack")
    assert abs(tc - (25 + 1000 * np.exp(-3.635) + 3.0)) < 1e-9
    assert PV.cell_temperature(0.0, 20.0, 3.0) == 20.0


# ---------------------------------------------------------------- finance


def test_npv_irr_payback():
    flows = np.array([-1000.0] + [100.0] * 20)
    # Annuity: 100 · (1 − 1.05⁻²⁰)/0.05 = 1246.22
    assert abs(F.npv(flows, 0.05) - 246.2210) < 1e-3
    assert abs(F.npv(flows, F.irr(flows))) < 1e-6
    assert abs(F.irr(flows) - 0.07753) < 1e-4
    assert F.payback(1000.0, np.full(20, 100.0)) == 10.0
    assert F.payback(1000.0, np.full(5, 100.0)) == float("inf")
    assert abs(F.payback(250.0, np.full(5, 100.0)) - 2.5) < 1e-12


def test_monte_carlo_bounds():
    mc = F.monte_carlo(8.0, 0.0, np.full(24, 1500.0), n=400)
    lo, mid, hi = mc["npv_q"]
    assert lo < mid < hi
    # Deterministic bounds: cheapest panels with fastest escalation, priciest with slowest.
    costs = F.Costs()
    best = F.evaluate(8, 0, np.full(24, 1500.0), costs, 2.12, 0, 0.04, np.zeros(25, int))["npv"]
    worst = F.evaluate(8, 0, np.full(24, 1500.0), costs, 2.71, 0, 0.01, np.zeros(25, int))["npv"]
    assert worst < lo and hi < best


# ---------------------------------------------------------------- shading


def test_wall_due_south_blocks_low_winter_sun_only():
    sc = S.Scene(array=S.Array(rows=1, cols=2, eave_z=3.0),
                 boxes=[S.Box(cx=0.0, cy=-6.0, width=40.0, depth=1.0, height=8.0)])
    pts, _ = S.sample_points(sc.array)
    low = S.transmission(sc, pts, S.direction(180.0, 20.0))
    high = S.transmission(sc, pts, S.direction(180.0, 80.0))
    assert low.max() == 0.0 and high.min() == 1.0


def test_tree_crown_beer_lambert():
    tree = S.Tree(x=0.0, y=-10.0, crown_z=5.0, crown_r=3.0, trunk_r=0.1, k=0.5)
    o = np.array([[0.0, 0.0, 5.0]])
    d = np.array([0.0, -1.0, 0.0])  # straight through the centre: chord = diameter
    assert abs(S._tree_transmission(o, d, tree)[0] - np.exp(-0.5 * 6.0)) < 1e-12
    o2 = np.array([[0.0, 0.0, 5.0 + 2.0]])  # 2 m above the centre: chord 2√5
    assert abs(S._tree_transmission(o2, d, tree)[0] - np.exp(-0.5 * 2 * np.sqrt(5))) < 1e-12
    assert S._tree_transmission(np.array([[0.0, 0.0, 9.0]]), d, tree)[0] == 1.0


def test_open_sky_view_is_one_and_lookup_interpolates():
    sc = S.Scene()
    assert S.sky_view(sc) == 1.0
    tab = S.shade_table(S.Scene(array=S.Array(rows=1, cols=1), boxes=[S.Box(0, -8, 30, 1, 6)]), step=10.0)
    assert np.all(S.lookup(tab, "mlpe", [180.0, 0.0], [-5.0, -1.0]) == 1.0)
    v = S.lookup(tab, "mlpe", 180.0, 40.0)
    assert 0.0 <= v <= 1.0


# ---------------------------------------------------------------- outage


def test_island_energy_accounting():
    rng = np.random.default_rng(0)
    pv = np.clip(np.sin(np.arange(72) / 24 * 2 * np.pi - 1.6), 0, None) * 4
    load = rng.uniform(0.3, 1.2, 72)
    s, u, soc = O.island(pv, load, 10.0, 5.0)
    assert np.allclose(s + u, load)
    assert soc.min() >= -1e-12 and soc.max() <= 10.0 + 1e-12
    # Without a battery, unserved energy is exactly the night-time shortfall.
    s0, u0, _ = O.island(pv, load, 0.0, 5.0)
    assert np.isclose(u0.sum(), np.maximum(load - pv, 0).sum())
    # More storage never serves less.
    assert O.island(pv, load, 20.0, 5.0)[1].sum() <= u.sum() + 1e-12
