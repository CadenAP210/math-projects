import datetime as dt

import numpy as np
import pytest

from sunplan import dispatch as D
from sunplan import tariff as T

UTC = dt.timezone.utc


def synthetic(days=30, seed=0, pv_kw=6.0):
    """A month of made-up but realistic hours: a solar bell curve with random clouds and an evening-peaked load."""
    rng = np.random.default_rng(seed)
    t0 = dt.datetime(2026, 7, 1, 4, tzinfo=UTC).timestamp()
    unix = t0 + 3600.0 * np.arange(24 * days)
    h = (np.arange(24 * days) + 20) % 24  # local hour (EDT)
    sun = np.clip(np.sin((h - 6.5) / 13 * np.pi), 0, None) * pv_kw * 0.8
    pv = sun * rng.uniform(0.3, 1.0, size=days).repeat(24)
    load = 1.2 + 1.3 * np.exp(-((h - 19) / 3.0) ** 2) + 0.6 * np.exp(-((h - 14) / 3.0) ** 2) + rng.uniform(0, 0.3, 24 * days)
    return unix, pv, load


@pytest.mark.parametrize("tar", [T.RS1, T.RTR1, T.NET_BILLING], ids=lambda t: t.name)
@pytest.mark.parametrize("seed", [0, 1])
def test_ipm_matches_highs(tar, seed):
    unix, pv, load = synthetic(seed=seed)
    lp = D.build_month(pv, load, T.on_peak(unix), D.Battery(), tar, carry_in=30.0 * seed)
    a = D.ipm(lp)
    b = D.solve_highs(lp)
    assert a.status == "optimal"
    assert abs(a.objective - b.objective) < 1e-5 * max(1.0, abs(b.objective))
    assert np.abs(lp.matvec(a.x) - lp.b).max() < 1e-6
    assert np.all(a.x >= -1e-9) and np.all(a.x <= lp.u + 1e-9)


def test_ipm_matches_project15_dense_solver():
    from lp import ipm as dense  # project 15's general interior-point method

    unix, pv, load = synthetic(days=3)
    lp = D.build_month(pv, load, T.on_peak(unix), D.Battery(), T.RTR1)
    mine = D.ipm(lp)
    keep = lp.u > 0  # project 15's solver wants a strict interior; variables fixed at zero are dropped
    ref = dense.solve(lp.dense()[:, keep], lp.b, lp.c[keep], u=lp.u[keep])
    assert ref.status == "optimal"
    assert abs(mine.objective - (ref.objective + lp.const)) < 1e-6


def test_banded_cholesky_and_border_solve_match_dense():
    unix, pv, load = synthetic(days=4)
    lp = D.build_month(pv, load, T.on_peak(unix), D.Battery(), T.RTR1)
    rng = np.random.default_rng(3)
    d = rng.uniform(0.1, 10.0, len(lp.c))
    ns = D.BandedNormal(lp)
    ns.factor(d, reg=0.0)
    A = lp.dense()
    M = (A * d) @ A.T
    rhs = rng.normal(size=len(lp.b))
    assert np.allclose(ns.solve(rhs), np.linalg.solve(M, rhs), rtol=1e-8, atol=1e-10)


def test_lp_objective_is_the_bill():
    """The LP's cost (minus battery wear and the tie-breaker) is exactly the tariff's bill for the same flows,
    which checks that the linearized bill agrees with the real one at the optimum."""
    unix, pv, load = synthetic(seed=2, pv_kw=3.0)
    bat = D.Battery(wear_per_kwh=0.0)
    for tar in (T.RS1, T.RTR1, T.NET_BILLING):
        lp = D.build_month(pv, load, T.on_peak(unix), bat, tar)
        res = D.ipm(lp)
        f = D.unpack(lp, res.x)
        bill = T.monthly_bill(f["grid"], f["export"], unix, tar, year_end=False)
        assert bill["total"][0] > tar.minimum  # the minimum bill is outside the LP
        tie = 1e-6 * f["charge"].sum()
        assert abs(res.objective - tie - bill["total"][0]) < 1e-4


def test_energy_balance_and_storage_physics():
    unix, pv, load = synthetic(seed=4)
    bat = D.Battery()
    lp = D.build_month(pv, load, T.on_peak(unix), bat, T.RTR1)
    f = D.unpack(lp, D.ipm(lp).x)
    assert np.allclose(pv + f["discharge"] + f["grid"], load + f["charge"] + f["export"], atol=1e-6)
    s_prev = np.r_[lp.index["s0"] + lp.index["e_min"], f["soc"][:-1]]
    assert np.allclose(f["soc"], s_prev + bat.eta_charge * f["charge"] - f["discharge"] / bat.eta_discharge, atol=1e-6)
    assert f["soc"].min() >= bat.soc_min * bat.capacity_kwh - 1e-6
    assert f["charge"].max() <= bat.power_kw + 1e-6
    assert np.all(f["export"] <= pv + 1e-6)


def test_battery_is_worthless_under_flat_net_metering():
    unix, pv, load = synthetic(seed=5)
    on = T.on_peak(unix)
    with_b = D.ipm(D.build_month(pv, load, on, D.Battery(wear_per_kwh=0.0), T.RS1)).objective
    without = D.ipm(D.build_month(pv, load, on, D.Battery(capacity_kwh=0.0), T.RS1)).objective
    assert abs(with_b - without) < 1e-3


def test_time_of_use_arbitrage_charges_off_peak_and_discharges_on_peak():
    unix, pv, load = synthetic(seed=6, pv_kw=0.0)
    on = T.on_peak(unix)
    lp = D.build_month(pv, load, on, D.Battery(), T.RTR1)
    f = D.unpack(lp, D.ipm(lp).x)
    assert f["discharge"][on].sum() > 0.95 * f["discharge"].sum()
    assert f["charge"][~on].sum() > 0.95 * f["charge"].sum()
    # Spread 20.9¢ against round-trip loss (1 − 0.9025) and wear: worth cycling, about one cycle a weekday.
    cycles = f["discharge"].sum() / ((1 - 0.1) * 13.5)
    weekdays = len(set(T.local_fields(unix)["days"][on]))
    assert 0.8 * weekdays < cycles < 1.2 * weekdays


def test_no_simultaneous_charge_and_discharge():
    unix, pv, load = synthetic(seed=7)
    lp = D.build_month(pv, load, T.on_peak(unix), D.Battery(), T.NET_BILLING)
    f = D.unpack(lp, D.ipm(lp).x)
    assert np.sum((f["charge"] > 1e-4) & (f["discharge"] > 1e-4)) <= 2


def test_net_metering_credit_carries_over():
    unix, pv, load = synthetic(seed=8, pv_kw=40.0)  # exports far more than it uses
    b = T.monthly_bill(np.maximum(load - pv, 0), np.maximum(pv - load, 0), unix, T.RS1, carry0=0.0, year_end=False)
    assert b["billed"][0] == 0.0 and b["carry"][0] > 0
    assert b["total"][0] == T.RS1.minimum


def test_more_solar_than_off_peak_use_is_still_feasible_and_bounds_the_bill():
    # Big array, weekend-heavy sun: net off-peak use goes negative, where the LP's linear off-peak credit is an
    # upper bound on the real (concave) charge.
    unix, pv, load = synthetic(seed=9, pv_kw=30.0)
    lp = D.build_month(pv, load, T.on_peak(unix), D.Battery(wear_per_kwh=0.0), T.RTR1)
    res = D.ipm(lp)
    assert res.status == "optimal"
    assert abs(res.objective - D.solve_highs(lp).objective) < 1e-5
    f = D.unpack(lp, res.x)
    bill = T.monthly_bill(f["grid"], f["export"], unix, T.RTR1, year_end=False)
    raw = bill["total"][0] if bill["total"][0] > T.RTR1.minimum else None
    if raw is not None:
        assert res.objective >= raw - 1e-4
