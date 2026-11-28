"""The web page's entry points. Each takes and returns plain JSON-friendly values.

The weather (24 years of hourly NASA POWER data for the Miami site) and the house's load arrive as compact
binary files, written by scripts/analyze.py; see weather_bin() there for the layout.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np

from sunplan import dispatch as D
from sunplan import irradiance as irr
from sunplan import outage as O
from sunplan import planner as P
from sunplan import pv as PV
from sunplan import shading as S
from sunplan import solarpos as SP
from sunplan import tariff as T

UTC = dt.timezone.utc
HERE = Path(__file__).resolve().parents[1]
_house = None
_meta = None


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def house() -> P.House:
    global _house, _meta
    if _house is None:
        _meta = json.loads((HERE / "data/web/metrics.json").read_text())["weather_bin"]
        n = _meta["hours"]
        raw = np.frombuffer((HERE / "data/web/weather.bin").read_bytes(), dtype="<i2").astype(float)
        ghi, dni, dhi, t, wnd = (raw[i * n : (i + 1) * n] for i in range(5))
        w = {"unix": _meta["t0"] + 3600.0 * np.arange(n), "ghi": ghi, "dni": dni, "dhi": dhi,
             "t2m": t / 10.0, "ws10m": wnd / 10.0}
        lr = np.frombuffer((HERE / "data/web/load.bin").read_bytes(), dtype="<f4").astype(float)
        m = len(lr) // 3
        load = {"total": lr[:m], "critical": lr[m : 2 * m], "cooling": lr[2 * m :]}
        _house = P.House(P.Site(), weather=w, load=load)
    return _house


def warm():
    h = house()
    return {"years": h.years, "balance_c": h.t_bal}


# ---------------------------------------------------------------- the sun


def sunpath(lat: float = 25.75, lon: float = -80.33, year: int = 2026, utc_offset: float = -5.0):
    """Sun-path diagram: the day's path on the 21st of each month, and for each clock hour (standard time) the
    analemma traced through the year."""
    paths = []
    for month in (6, 5, 4, 3, 2, 1, 12):
        t0 = dt.datetime(year, month, 21, tzinfo=UTC).timestamp() - utc_offset * 3600
        t = t0 + 600.0 * np.arange(144)
        p = SP.position(t, lat, lon)
        up = p["elevation"] > -1
        paths.append({"month": month, "az": p["azimuth"][up].round(2), "el": p["elevation"][up].round(2),
                      "minute": (np.arange(144) * 10)[up]})
    ana = []
    days = np.arange(0, 365, 3)
    t_year = dt.datetime(year, 1, 1, tzinfo=UTC).timestamp() - utc_offset * 3600
    for hour in range(5, 21):
        t = t_year + days * 86400.0 + hour * 3600.0
        p = SP.position(t, lat, lon)
        ana.append({"hour": hour, "az": p["azimuth"].round(2), "el": p["elevation"].round(2), "day": days})
    return _clean({"paths": paths, "analemmas": ana})


def sun_at(lat: float, lon: float, date: str, minute: float, utc_offset: float | None = None):
    """Sun position and the day's events. minute is local clock minutes after midnight; utc_offset defaults to
    Eastern time with daylight saving."""
    y, m, d = (int(v) for v in date.split("-"))
    midnight_utc = dt.datetime(y, m, d, tzinfo=UTC).timestamp()
    if utc_offset is None:
        utc_offset = float(T.utc_offset_hours([midnight_utc + 12 * 3600 + 5 * 3600])[0])
    t = midnight_utc + (minute - utc_offset * 60) * 60
    p = SP.position([t], lat, lon)
    ev = SP.day_events(y, m, d, lat, lon)
    loc = {k: (v + utc_offset * 60) if v == v else None for k, v in ev.items()}
    return _clean({"azimuth": p["azimuth"][0], "elevation": p["elevation"][0], "eot": p["eot"][0],
                   "declination": p["declination"][0], "solar_time": p["solar_time"][0],
                   "hour_angle": p["hour_angle"][0], "utc_offset": utc_offset, **{f"{k}_local": v for k, v in loc.items()}})


def clock_year(lat: float = 25.75, lon: float = -80.33, year: int = 2026):
    """Solar noon on the wall clock (with daylight time) and the equation of time, day by day."""
    noon, eot, off = [], [], []
    for k in range(365):
        d = dt.date(year, 1, 1) + dt.timedelta(days=k)
        ev = SP.day_events(d.year, d.month, d.day, lat, lon)
        t = dt.datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() + ev["noon"] * 60
        o = float(T.utc_offset_hours([t])[0])
        noon.append(ev["noon"] + o * 60)
        eot.append(float(SP.sun_terms(SP.julian_day(t))["eot"]))
        off.append(o)
    return _clean({"noon": np.round(noon, 2), "eot": np.round(eot, 3), "offset": off})


# ---------------------------------------------------------------- the roof


def _system(dc_kw, tilt, azimuth):
    return PV.System(dc_kw=dc_kw, ac_kw=min(7.6 * dc_kw / 8.0, dc_kw / 1.05), tilt=tilt, azimuth=azimuth)


def orientation(tilt: float = 20.0, azimuth: float = 180.0, dc_kw: float = 8.0, year: int = 2018):
    t0 = time.time()
    h = house()
    s = _system(dc_kw, tilt, azimuth)
    r = h.solar(year, s)
    f = T.local_fields(P.year_hours(year))
    monthly = np.bincount(f["month"] - 1, r["ac_kwh"], 12)
    on = T.on_peak(P.year_hours(year))
    return _clean({"annual_kwh": r["ac_kwh"].sum(), "monthly_kwh": monthly.round(1),
                   "on_peak_share": r["ac_kwh"][on].sum() / max(r["ac_kwh"].sum(), 1e-9),
                   "specific_yield": r["ac_kwh"].sum() / dc_kw, "seconds": time.time() - t0})


# ---------------------------------------------------------------- the battery


def month_dispatch(year: int = 2018, month: int = 7, dc_kw: float = 8.0, tilt: float = 20.0, azimuth: float = 180.0,
                   battery_kwh: float = 13.5, power_kw: float = 5.0, tariff: str = "rtr1", wear: float = 0.02,
                   grid_charging: bool = True):
    h = house()
    tar = T.TARIFFS[tariff]
    u = P.year_hours(year)
    f = T.local_fields(u)
    m = f["month"] == month
    um = u[m]
    load = h.load(year)[m]
    pvk = h.solar(year, _system(dc_kw, tilt, azimuth))["ac_kwh"][m] if dc_kw > 0 else np.zeros(m.sum())
    on = T.on_peak(um)
    bat = D.Battery(capacity_kwh=battery_kwh, power_kw=power_kw, wear_per_kwh=wear, grid_charging=grid_charging)
    t0 = time.time()
    if battery_kwh > 0:
        lp = D.build_month(pvk, load, on, bat, tar, soc0=bat.soc_min * battery_kwh + 0.5 * (bat.soc_max - bat.soc_min) * battery_kwh)
        res = D.ipm(lp)
        fl = D.unpack(lp, res.x)
        # Under net metering, buying and selling in the same hour cost the same as their difference, so the LP is
        # free to do both. Net them so the chart shows what the meter would.
        net = fl["grid"] - fl["export"]
        fl["grid"], fl["export"] = np.maximum(net, 0.0), np.maximum(-net, 0.0)
        info = {"status": res.status, "iterations": res.iterations, "variables": len(lp.c), "constraints": len(lp.b),
                "history": [[k, mu, rp, rd] for k, mu, rp, rd, _, _ in res.history]}
    else:
        fl = {"grid": np.maximum(load - pvk, 0), "export": np.maximum(pvk - load, 0), "charge": np.zeros_like(load),
              "discharge": np.zeros_like(load), "soc": np.zeros_like(load)}
        info = {"status": "no battery", "iterations": 0, "variables": 0, "constraints": 0, "history": []}
    info["seconds"] = time.time() - t0
    nosolar = T.monthly_bill(load, np.zeros_like(load), um, T.RS1, year_end=False)["total"][0]
    solar_only = T.monthly_bill(np.maximum(load - pvk, 0), np.maximum(pvk - load, 0), um, tar, year_end=False)["total"][0]
    with_bat = T.monthly_bill(fl["grid"], fl["export"], um, tar, year_end=False)["total"][0]
    return _clean({
        "start_unix": um[0], "local_hour0": int(f["hour"][m][0]), "dow0": int(f["dow"][m][0]),
        "pv": pvk.round(3), "load": load.round(3), "grid": fl["grid"].round(3), "export": fl["export"].round(3),
        "charge": fl["charge"].round(3), "discharge": fl["discharge"].round(3), "soc": fl["soc"].round(3),
        "on_peak": on.astype(int), "bills": {"no_solar_rs1": nosolar, "solar_only": solar_only, "solar_battery": with_bat},
        "lp": info, "capacity": battery_kwh,
    })


# ---------------------------------------------------------------- shade


def _scene(spec: dict) -> S.Scene:
    a = spec.get("array", {})
    arr = S.Array(tilt=a.get("tilt", 20.0), azimuth=a.get("azimuth", 180.0), rows=a.get("rows", 2), cols=a.get("cols", 10),
                  eave_z=a.get("eave_z", 3.5), samples=2)
    boxes = [S.Box(b["cx"], b["cy"], b["width"], b["depth"], b["height"], b.get("rotation", 0.0)) for b in spec.get("boxes", [])]
    trees = [S.Tree(t["x"], t["y"], t["crown_z"], t["crown_r"], t.get("trunk_r", 0.3), t.get("k", 0.5)) for t in spec.get("trees", [])]
    return S.Scene(arr, boxes, trees)


def shade(scene: dict, dc_kw: float = 8.0, year: int = 2018):
    t0 = time.time()
    sc = _scene(scene)
    tab = S.shade_table(sc, step=3.0)
    sv = S.sky_view(sc, n=240)
    h = house()
    s = _system(dc_kw, sc.array.tilt, sc.array.azimuth)
    g = h.geometry(year, s.tilt, s.azimuth)
    base = h.solar(year, s)["ac_kwh"]
    f = T.local_fields(P.year_hours(year))
    out = {"sky_view": sv, "unshaded_kwh": base.sum()}
    for key in ("mlpe", "string"):
        sb = S.lookup(tab, key, g["azimuth"], 90 - g["zenith"])
        a = h.solar(year, s, shade_beam=sb, shade_sky=sv)["ac_kwh"]
        out[key] = {"annual_kwh": a.sum(), "loss": 1 - a.sum() / base.sum(),
                    "monthly_loss": [1 - a[f["month"] == mm].sum() / base[f["month"] == mm].sum() for mm in range(1, 13)]}
    # Horizon mask as seen from the middle of the array: the highest blocked elevation per azimuth.
    mid = np.array([[0.0, 0.0, sc.array.eave_z + 0.5 * sc.array.rows * sc.array.module_h * math.sin(math.radians(sc.array.tilt))]])
    azs = np.arange(0, 361, 3.0)
    mask = []
    for az in azs:
        top = 0.0
        for el in np.arange(1.0, 80.0, 1.5):
            if S.transmission(sc, mid, S.direction(az, el)[None, :][0])[0] < 0.5:
                top = el
        mask.append(top)
    out["mask"] = {"az": azs, "el": mask}
    out["table"] = {"az": tab["az"], "el": tab["el"], "mlpe": np.round(tab["mlpe"], 3)}
    out["seconds"] = time.time() - t0
    return _clean(out)


# ---------------------------------------------------------------- outage


def outage(battery_kwh: float = 13.5, power_kw: float = 5.0, dc_kw: float = 8.0, days: int = 7,
           critical_scale: float = 1.0, ac_share: float = 0.0, step_days: int = 3):
    t0 = time.time()
    h = house()
    s = _system(dc_kw, 20.0, 180.0)
    pvy, crit = {}, {}
    starts = []
    for y in h.years:
        u = P.year_hours(y)
        f = T.local_fields(u)
        pvy[y] = h.solar(y, s)["ac_kwh"] if dc_kw > 0 else np.zeros(len(u))
        crit[y] = h.load(y, "critical") * critical_scale + ac_share * h.load(y, "cooling")
        idx = np.flatnonzero((f["month"] >= 8) & (f["month"] <= 10) & (f["hour"] == 18))[::step_days]
        starts += [(y, int(i)) for i in idx]
    fr, full = O.survival(starts, pvy, crit, battery_kwh, power_kw, days=days)
    # Irma replay.
    u = P.year_hours(2017)
    i0 = int(np.searchsorted(u, dt.datetime(2017, 9, 10, 23, tzinfo=UTC).timestamp()))
    p, l_ = pvy[2017][i0 : i0 + 24 * days], crit[2017][i0 : i0 + 24 * days]
    sv, un, soc = O.island(p, l_, battery_kwh, power_kw)
    local0 = int(T.local_fields(u[i0 : i0 + 1])["hour"][0])
    return _clean({"irma_local_hour0": local0,"full": full.mean(), "served": fr.mean(), "worst": fr.min(), "n": len(fr),
                   "per_day": crit[2018].sum() / 365,
                   "irma": {"pv": p.round(3), "load": l_.round(3), "soc": soc.round(3), "unserved": un.round(3)},
                   "seconds": time.time() - t0})


def dispatch(fn: str, args: str) -> str:
    kwargs = json.loads(args) if args else {}
    return json.dumps(globals()[fn](**kwargs), allow_nan=False)
