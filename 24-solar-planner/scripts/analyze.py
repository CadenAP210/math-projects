"""Every number in the README, and the page's data files.

    python3 scripts/analyze.py            (about 10 minutes on 8 cores; parts are cached in results/)

Writes results/metrics.json and data/web/{metrics.json, weather.bin}.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sunplan import data, dispatch, finance, irradiance as irr, outage, planner, pv, shading, solarpos, tariff  # noqa: E402

RES = ROOT / "results"
WEB = ROOT / "data" / "web"
UTC = dt.timezone.utc
SYSTEM = pv.System(dc_kw=8.0, ac_kw=7.6, tilt=20, azimuth=180)
PV_SIZES = [4.0, 6.0, 8.0, 10.0, 12.0]
BATTERIES = [0.0, 13.5, 27.0]
TARIFFS = ["rs1", "rtr1", "netbill"]


def r(x, n=4):
    if isinstance(x, (list, tuple)):
        return [r(v, n) for v in x]
    if isinstance(x, np.ndarray):
        return [r(float(v), n) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    return x


# ------------------------------------------------------------------ 1. solar position


def check_solarpos() -> dict:
    ref = json.loads((ROOT / "tests" / "noaa_reference.json").read_text())
    worst = {"elevation": 0.0, "azimuth": 0.0, "eot": 0.0, "declination": 0.0, "events_min": 0.0}
    for place in sorted({c["place"] for c in ref}):
        cs = [c for c in ref if c["place"] == place]
        p = solarpos.position([c["unix"] for c in cs], cs[0]["lat"], cs[0]["lon"])
        el = np.array([c["elevation"] for c in cs])
        worst["elevation"] = max(worst["elevation"], float(np.abs(p["elevation"] - el).max()))
        up = el > 0
        da = np.abs((p["azimuth"] - np.array([c["azimuth"] for c in cs]) + 180) % 360 - 180)
        worst["azimuth"] = max(worst["azimuth"], float(da[up].max()))
        worst["eot"] = max(worst["eot"], float(np.abs(p["eot"] - [c["eot"] for c in cs]).max()))
        worst["declination"] = max(worst["declination"], float(np.abs(p["declination"] - [c["declination"] for c in cs]).max()))
        for c in cs:
            d = dt.datetime.fromtimestamp(c["unix"], UTC)
            ev = solarpos.day_events(d.year, d.month, d.day, c["lat"], c["lon"])
            for k in ("noon", "sunrise", "sunset"):
                v = c[f"{k}_utc_min"]
                if v is not None and np.isfinite(ev[k]):
                    worst["events_min"] = max(worst["events_min"], abs((ev[k] - v + 720) % 1440 - 720))
    # Miami's solar noon on the clock through 2026, and the equation of time.
    lat, lon = data.SITES["miami"]
    days, noon_clock, eot = [], [], []
    for k in range(365):
        d = dt.date(2026, 1, 1) + dt.timedelta(days=k)
        ev = solarpos.day_events(d.year, d.month, d.day, lat, lon)
        t = dt.datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() + ev["noon"] * 60
        off = float(tariff.utc_offset_hours([t])[0])
        noon_clock.append(ev["noon"] + off * 60)
        eot.append(float(solarpos.sun_terms(solarpos.julian_day(t))["eot"]))
        days.append(k)
    return {"n_cases": len(ref), "worst": worst, "noon_clock_min": r(np.array(noon_clock), 2),
            "eot_min": r(np.array(eot), 3), "noon_range": [min(noon_clock), max(noon_clock)],
            "eot_range": [min(eot), max(eot)]}


# ------------------------------------------------------------------ 2. clear sky and the weather data


def check_clearsky(house: planner.House) -> dict:
    out = {}
    lat, lon = house.site.lat, house.site.lon
    rows = []
    for y in (2018, 2023):
        w = house.weather(y)
        g = irr.hourly_geometry(planner.year_hours(y), lat, lon, 0.0, 180.0)
        cz_h = g["cosz"]
        # Bird at the sunlit-centre zenith, scaled to the hour by the sunlit fraction.
        b = irr.bird_clear_sky(g["zenith"], g["distance"])
        ghi_bird = b["ghi"] * g["lit"] * np.where(g["lit"] > 0, cz_h / np.maximum(np.cos(np.radians(g["zenith"])) * g["lit"], 1e-9), 0)
        day = w["clr_ghi"] > 10
        rows.append((ghi_bird[day], w["clr_ghi"][day], w["ghi"][day], w["dhi"][day],
                     irr.erbs(w["ghi"], g["zenith"], g["distance"])[day]))
        out[f"bird_vs_power_{y}"] = {
            "annual_bird_kwh_m2": float(ghi_bird.sum() / 1000), "annual_power_clr_kwh_m2": float(w["clr_ghi"].sum() / 1000),
            "annual_allsky_kwh_m2": float(w["ghi"].sum() / 1000),
            "hourly_rmse_wm2": float(np.sqrt(np.mean((ghi_bird[day] - w["clr_ghi"][day]) ** 2))),
            "hourly_bias_wm2": float(np.mean(ghi_bird[day] - w["clr_ghi"][day])),
        }
    bb, pc, ga, dh, de = (np.concatenate(z) for z in zip(*rows))
    out["diffuse_share_power"] = float(dh.sum() / ga.sum())
    out["diffuse_share_erbs"] = float(de.sum() / ga.sum())
    yrs = [float(house.weather(y)["ghi"].sum() / 1000) for y in house.years]
    out["ghi_by_year"] = r(np.array(yrs), 1)
    out["years"] = house.years
    # A clear June day for the page: Bird against POWER's clear-sky and all-sky series.
    u = planner.year_hours(2018)
    i0 = int(np.searchsorted(u, dt.datetime(2018, 4, 21, 5, tzinfo=UTC).timestamp()))
    w = house.weather(2018)
    g = irr.hourly_geometry(u[i0 : i0 + 72], lat, lon, 0.0, 180.0)
    b = irr.bird_clear_sky(g["zenith"], g["distance"])
    out["sample_days"] = {"start": "2018-04-21", "bird": r(b["ghi"] * g["cosz"] / np.maximum(np.cos(np.radians(g["zenith"])), 1e-9) * (g["lit"] > 0), 1),
                          "power_clear": r(w["clr_ghi"][i0 : i0 + 72], 1), "power_all": r(w["ghi"][i0 : i0 + 72], 1)}
    return out


# ------------------------------------------------------------------ 3. orientation sweep


TILTS = np.arange(0, 62, 2.0)
AZIMUTHS = np.arange(90, 272.5, 7.5)


def _sweep_year(args):
    y, lat, lon = args
    house = planner.House()
    w = house.weather(y)
    u = planner.year_hours(y)
    on = tariff.on_peak(u)
    price_rtr = np.where(on, 0.12258 + 0.14636, 0.12258 - 0.06255)
    res = {"kwh": np.zeros((len(TILTS), len(AZIMUTHS))), "rtr": np.zeros((len(TILTS), len(AZIMUTHS))),
           "clear": np.zeros((len(TILTS), len(AZIMUTHS)))}
    for j, az in enumerate(AZIMUTHS):
        g = irr.hourly_geometry(u, lat, lon, TILTS, np.full(len(TILTS), az))
        comp = irr.poa(w["ghi"], w["dni"], w["dhi"], g, TILTS)["total"]
        res["kwh"][:, j] = comp.sum(0) / 1000
        res["rtr"][:, j] = (comp * price_rtr[:, None]).sum(0) / 1000
        if y == 2018:
            b = irr.bird_clear_sky(g["zenith"], g["distance"])
            scale = np.where(g["lit"] > 0, g["cosz"] / np.maximum(np.cos(np.radians(g["zenith"])), 1e-9), 0.0)
            ghi_c, dhi_c, dni_c = b["ghi"] * scale, b["dhi"] * scale, b["dni"]
            res["clear"][:, j] = irr.poa(ghi_c, dni_c, dhi_c, g, TILTS)["total"].sum(0) / 1000
    return y, res


def sweep(house: planner.House) -> dict:
    cache = RES / "sweep.npz"
    if cache.exists():
        z = np.load(cache)
        kwh, rtr, clear = z["kwh"], z["rtr"], z["clear"]
    else:
        lat, lon = house.site.lat, house.site.lon
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
            out = dict(ex.map(_sweep_year, [(y, lat, lon) for y in house.years]))
        kwh = np.array([out[y]["kwh"] for y in house.years])
        rtr = np.array([out[y]["rtr"] for y in house.years])
        clear = out[2018]["clear"]
        np.savez(cache, kwh=kwh, rtr=rtr, clear=clear)
    mean_kwh, mean_rtr = kwh.mean(0), rtr.mean(0)

    def best(a):
        i, j = np.unravel_index(np.argmax(a), a.shape)
        return {"tilt": float(TILTS[i]), "azimuth": float(AZIMUTHS[j]), "value": float(a[i, j])}

    flat = mean_kwh[0, 0]
    south = list(AZIMUTHS).index(180.0)
    west = list(AZIMUTHS).index(270.0)
    return {
        "tilts": r(TILTS, 1), "azimuths": r(AZIMUTHS, 1),
        "kwh": [r(row, 1) for row in mean_kwh], "rtr": [r(row, 2) for row in mean_rtr],
        "clear": [r(row, 1) for row in clear],
        "best_kwh": best(mean_kwh), "best_rtr": best(mean_rtr), "best_clear": best(clear),
        "flat_kwh": float(flat), "south20_kwh": float(mean_kwh[10, south]), "west20_kwh": float(mean_kwh[10, west]),
        "south20_rtr": float(mean_rtr[10, south]), "west20_rtr": float(mean_rtr[10, west]),
        "best_kwh_by_year": [best(k)["tilt"] for k in kwh],
        "rtr_per_kwh_best": float(best(mean_rtr)["value"] / mean_kwh[list(TILTS).index(best(mean_rtr)["tilt"]), list(AZIMUTHS).index(best(mean_rtr)["azimuth"])]),
    }


# ------------------------------------------------------------------ 4. validation against real systems


VALIDATION = {
    10723: pv.System(dc_kw=8.64, ac_kw=7.6, tilt=18, azimuth=270, gamma=-0.0041),
    11242: pv.System(dc_kw=11.7, ac_kw=7.6, tilt=1, azimuth=180, gamma=-0.0041),
}


def validate() -> dict:
    w = data.weather("davie")
    lat, lon = data.SITES["davie"]
    out = {}
    for sid, sysm in VALIDATION.items():
        res_models = {}
        for sky in ("isotropic", "haydavies", "reindl"):
            s = pv.System(**{**sysm.__dict__, "sky": sky})
            g = irr.hourly_geometry(w["unix"], lat, lon, s.tilt, s.azimuth)
            res_models[sky] = pv.simulate(w, g, s)
        sim = res_models["haydavies"]
        days, kwh = data.pvdaq(sid)
        f = tariff.local_fields(w["unix"])
        dkey = f["days"]
        mod = {}
        for k, v in zip(dkey, sim["ac_kwh"]):
            mod[k] = mod.get(k, 0.0) + v
        ds = np.array([(dt.date.fromisoformat(d) - dt.date(1970, 1, 1)).days for d in days])
        m = np.array([mod.get(d, np.nan) for d in ds])
        # Days with a reading below 2% of the model are outages or missing uploads, not weather.
        ok = np.isfinite(m) & (kwh > 0.02 * np.maximum(m, 1e-9)) & (kwh > 0.2)
        dates = [dt.date(1970, 1, 1) + dt.timedelta(days=int(d)) for d in ds[ok]]
        mon = {}
        for d, a, b in zip(dates, kwh[ok], m[ok]):
            key = (d.year, d.month)
            acc = mon.setdefault(key, [0.0, 0.0, 0])
            acc[0] += a
            acc[1] += b
            acc[2] += 1
        mkeys = sorted(k for k, v in mon.items() if v[2] >= 25)
        meas_m = np.array([mon[k][0] / mon[k][2] for k in mkeys])
        mod_m = np.array([mon[k][1] / mon[k][2] for k in mkeys])
        yrs = sorted({d.year for d in dates})
        ratio_y = []
        for y in yrs:
            sel = np.array([d.year == y for d in dates])
            if sel.sum() > 300:
                ratio_y.append((y, float(kwh[ok][sel].sum() / m[ok][sel].sum())))
        ry = np.array(ratio_y)
        slope = float(np.polyfit(ry[:, 0], ry[:, 1], 1)[0]) if len(ry) > 2 else float("nan")
        per_sky = {}
        for sky, s in res_models.items():
            mm = {}
            for k, v in zip(dkey, s["ac_kwh"]):
                mm[k] = mm.get(k, 0.0) + v
            mv = np.array([mm.get(d, np.nan) for d in ds])[ok]
            per_sky[sky] = float(kwh[ok].sum() / mv.sum())
        out[str(sid)] = {
            "system": {"dc_kw": sysm.dc_kw, "ac_kw": sysm.ac_kw, "tilt": sysm.tilt, "azimuth": sysm.azimuth},
            "days": int(ok.sum()), "measured_over_model": float(kwh[ok].sum() / m[ok].sum()),
            "by_sky_model": per_sky,
            "daily_r": float(np.corrcoef(kwh[ok], m[ok])[0, 1]),
            "daily_rmse_pct": float(np.sqrt(np.mean((kwh[ok] - m[ok]) ** 2)) / kwh[ok].mean() * 100),
            "monthly_r": float(np.corrcoef(meas_m, mod_m)[0, 1]),
            "monthly_rmse_pct": float(np.sqrt(np.mean((meas_m - mod_m) ** 2)) / meas_m.mean() * 100),
            "yearly_ratio": [[int(a), round(b, 4)] for a, b in ratio_y], "ratio_trend_per_year": slope,
            "monthly": {"keys": [f"{a}-{b:02d}" for a, b in mkeys], "measured": r(meas_m, 2), "model": r(mod_m, 2)},
            "daily_sample": {"measured": r(kwh[ok][::3], 2), "model": r(m[ok][::3], 2)},
            "clipped_share": float(sim["clipped_kwh"].sum() / (sim["ac_kwh"].sum() + sim["clipped_kwh"].sum())),
            "annual_model_kwh": float(sim["ac_kwh"].sum() / (len(w["unix"]) / 8766)),
        }
    return out


# ------------------------------------------------------------------ 5. bills over every weather year


def _bill_job(args):
    y, dc_kw, bat_kwh, tname = args
    house = planner.House()
    tar = tariff.TARIFFS[tname]
    base_rs1 = planner.annual(house, y, None, None, tariff.RS1)["bill"]
    sysm = pv.System(**{**SYSTEM.__dict__, "dc_kw": dc_kw, "ac_kw": min(SYSTEM.ac_kw * dc_kw / 8.0, dc_kw / 1.05)}) if dc_kw > 0 else None
    bat = dispatch.Battery(capacity_kwh=bat_kwh, power_kw=5.0 * bat_kwh / 13.5) if bat_kwh > 0 else None
    if sysm is None and bat is None:
        a = planner.annual(house, y, None, None, tar)
    else:
        a = planner.annual(house, y, sysm, bat, tar)
    out = {"bill": a["bill"], "base_rs1": base_rs1, "pv": a["pv"], "load": a["load"],
           "self": a.get("self_consumed", 0.0)}
    if bat is not None:
        fl = a["flows"]
        out["throughput"] = float(fl["discharge"].sum())
        out["lp_iterations"] = int(fl["iterations"].max())
    return (y, dc_kw, bat_kwh, tname), out


def bills(house: planner.House) -> dict:
    cache = RES / "bills.json"
    done = json.loads(cache.read_text()) if cache.exists() else {}
    jobs = []
    for y in house.years:
        for t in TARIFFS:
            for dc in [0.0] + PV_SIZES:
                for b in BATTERIES:
                    key = f"{y}|{dc}|{b}|{t}"
                    if key not in done:
                        jobs.append((y, dc, b, t))
    if jobs:
        t0 = time.time()
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
            for i, (k, v) in enumerate(ex.map(_bill_job, jobs, chunksize=2)):
                done["|".join(map(str, k))] = v
                if i % 100 == 0:
                    cache.write_text(json.dumps(done))
                    print(f"  bills {i}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
        cache.write_text(json.dumps(done))
    return done


def money(house: planner.House, bl: dict) -> dict:
    """Savings against the no-solar RS-1 bill (the bill a house pays today), for each configuration and
    tariff, and the Monte Carlo NPV and payback."""
    costs = finance.Costs()
    out = {}
    for t in TARIFFS:
        for dc in [0.0] + PV_SIZES:
            for b in BATTERIES:
                if dc == 0 and b == 0 and t != "rtr1":
                    continue
                sav = np.array([bl[f"{y}|0.0|0.0|rs1"]["bill"] - bl[f"{y}|{dc}|{b}|{t}"]["bill"] for y in house.years])
                mc = finance.monte_carlo(dc, b, sav, costs, n=2000, seed=int(dc * 10 + b + len(t)))
                key = f"{dc}|{b}|{t}"
                pvk = np.mean([bl[f"{y}|{dc}|{b}|{t}"]["pv"] for y in house.years])
                out[key] = {"dc_kw": dc, "battery_kwh": b, "tariff": t,
                            "savings_mean": float(sav.mean()), "savings_min": float(sav.min()),
                            "savings_max": float(sav.max()), "savings_by_year": r(sav, 1),
                            "npv_q": r(mc["npv_q"], 0), "payback_q": r(mc["payback_q"], 2),
                            "irr_q": r(mc["irr_q"], 4), "p_positive": mc["p_positive"],
                            "pv_kwh": float(pvk),
                            "throughput": float(np.mean([bl[f"{y}|{dc}|{b}|{t}"].get("throughput", 0) for y in house.years]))}
    return out


# ------------------------------------------------------------------ 6. one week of dispatch for the page


def dispatch_examples(house: planner.House) -> dict:
    y = 2018
    u = planner.year_hours(y)
    load = house.load(y)
    pvk = house.solar(y, SYSTEM)["ac_kwh"]
    out = {}
    for t in ("rtr1", "netbill"):
        fl = dispatch.run_year(u, pvk, load, dispatch.Battery(), tariff.TARIFFS[t])
        f = tariff.local_fields(u)
        both = int(np.sum((fl["charge"] > 1e-3) & (fl["discharge"] > 1e-3)))
        out[t] = {"simultaneous_hours": both,
                  "cycles": float(fl["discharge"].sum() / 13.5),
                  "on_peak_discharge_share": float(fl["discharge"][tariff.on_peak(u)].sum() / max(fl["discharge"].sum(), 1e-9)),
                  "grid_charge_kwh": float(np.maximum(fl["charge"] - np.maximum(pvk - load, 0), 0).sum())}
        if t == "rtr1":
            # Off-peak net constraint check: how close does it come to binding?
            offnet = []
            for k in np.unique(f["month_key"]):
                m = (f["month_key"] == k) & ~tariff.on_peak(u)
                offnet.append(float(fl["grid"][m].sum() - fl["export"][m].sum()))
            out[t]["min_offpeak_net_kwh"] = min(offnet)
    return out


# ------------------------------------------------------------------ 7. shading and 8. outages


def shade_results(house: planner.House) -> dict:
    sc = shading.example_scene()
    tab = shading.shade_table(sc)
    sv = shading.sky_view(sc, n=800)
    y = 2018
    g = house.geometry(y, SYSTEM.tilt, SYSTEM.azimuth)
    base = house.solar(y, SYSTEM)["ac_kwh"]
    out = {"sky_view": sv}
    for key in ("mlpe", "string"):
        sb = shading.lookup(tab, key, g["azimuth"], 90 - g["zenith"])
        a = house.solar(y, SYSTEM, shade_beam=sb, shade_sky=sv)["ac_kwh"]
        out[key] = {"annual_kwh": float(a.sum()), "loss": float(1 - a.sum() / base.sum())}
        f = tariff.local_fields(planner.year_hours(y))
        out[key]["loss_by_month"] = r(np.array([1 - a[f["month"] == mth].sum() / base[f["month"] == mth].sum() for mth in range(1, 13)]), 4)
    out["unshaded_kwh"] = float(base.sum())
    return out


def outage_results(house: planner.House) -> dict:
    pvy = {y: house.solar(y, SYSTEM)["ac_kwh"] for y in house.years}
    crit = {y: house.load(y, "critical") for y in house.years}
    starts = []
    for y in house.years:
        f = tariff.local_fields(planner.year_hours(y))
        idx = np.flatnonzero((f["month"] >= 8) & (f["month"] <= 10) & (f["hour"] == 18))
        starts += [(y, int(i)) for i in idx]
    caps = [0.0, 5.0, 10.0, 13.5, 20.0, 27.0, 40.0, 54.0]
    curves = {}
    for days in (3, 7, 14):
        full, frac, full_nopv = [], [], []
        for c in caps:
            fr, fu = outage.survival(starts, pvy, crit, c, max(5.0, 5.0 * c / 13.5), days=days)
            full.append(float(fu.mean()))
            frac.append(float(fr.mean()))
            zero = {y: np.zeros_like(v) for y, v in pvy.items()}
            _, fu0 = outage.survival(starts, zero, crit, c, max(5.0, 5.0 * c / 13.5), days=days)
            full_nopv.append(float(fu0.mean()))
        curves[str(days)] = {"full": full, "served": frac, "full_no_pv": full_nopv}
    # Hurricane Irma: landfall in the Keys on 10 September 2017; much of Miami-Dade was dark for days.
    u = planner.year_hours(2017)
    i0 = int(np.searchsorted(u, dt.datetime(2017, 9, 10, 23, tzinfo=UTC).timestamp()))
    p = pvy[2017][i0 : i0 + 24 * 7]
    l_ = crit[2017][i0 : i0 + 24 * 7]
    s, un, soc = outage.island(p, l_, 13.5, 5.0)
    w = house.weather(2017)
    return {"caps": caps, "curves": curves, "n_starts": len(starts),
            "critical_kwh_day": float(crit[2018].sum() / 365),
            "irma": {"start_utc": "2017-09-10T23:00Z", "pv": r(p, 3), "load": r(l_, 3), "soc": r(soc, 3),
                     "unserved_kwh": float(un.sum()), "ghi": r(w["ghi"][i0 : i0 + 24 * 7], 0),
                     "pv_days": r(p.reshape(7, 24).sum(1), 2)}}


# ------------------------------------------------------------------ web data


def weather_bin(house: planner.House) -> dict:
    """All years of hourly weather for the page, as little-endian int16: GHI, DNI, DHI (W/m²), temperature
    (0.1 °C) and wind (0.1 m/s), one block per variable. The 2018 load profiles go to load.bin as float32."""
    w = house.w
    t0 = planner.year_hours(house.years[0])[0]
    t1 = planner.year_hours(house.years[-1])[-1]
    sel = (w["unix"] >= t0) & (w["unix"] <= t1)
    arrs = [np.round(w["ghi"][sel]), np.round(w["dni"][sel]), np.round(w["dhi"][sel]),
            np.round(w["t2m"][sel] * 10), np.round(w["ws10m"][sel] * 10)]
    blob = np.concatenate([a.astype("<i2") for a in arrs])
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "weather.bin").write_bytes(blob.tobytes())
    lo = house.load18
    # float32: hourly use reaches 6 kWh, past what a scaled int16 can hold at useful resolution.
    loadblob = np.concatenate([np.asarray(lo[k], dtype="<f4") for k in ("total", "critical", "cooling")])
    (WEB / "load.bin").write_bytes(loadblob.tobytes())
    return {"t0": float(t0), "hours": int(sel.sum()), "years": house.years}


def main() -> None:
    RES.mkdir(exist_ok=True)
    house = planner.House()
    t = time.time()
    M: dict = {}
    M["solarpos"] = check_solarpos()
    print("solar position", f"{time.time() - t:.0f} s", M["solarpos"]["worst"])
    M["clearsky"] = check_clearsky(house)
    print("clear sky", json.dumps({k: v for k, v in M["clearsky"].items() if k.startswith("bird")}))
    M["sweep"] = sweep(house)
    print("sweep", M["sweep"]["best_kwh"], M["sweep"]["best_rtr"], M["sweep"]["best_clear"])
    M["validation"] = validate()
    for k, v in M["validation"].items():
        print("validation", k, {a: v[a] for a in ("measured_over_model", "daily_r", "monthly_r", "ratio_trend_per_year")})
    bl = bills(house)
    M["money"] = money(house, bl)
    M["baseline"] = {"bill_mean": float(np.mean([bl[f"{y}|0.0|0.0|rs1"]["bill"] for y in house.years])),
                     "load_mean": float(np.mean([bl[f"{y}|0.0|0.0|rs1"]["load"] for y in house.years])),
                     "bill_by_year": [round(bl[f"{y}|0.0|0.0|rs1"]["bill"], 1) for y in house.years]}
    M["dispatch"] = dispatch_examples(house)
    print("dispatch", M["dispatch"])
    M["shading"] = shade_results(house)
    print("shading", {k: v for k, v in M["shading"].items() if k != "mlpe" and k != "string"},
          M["shading"]["mlpe"]["loss"], M["shading"]["string"]["loss"])
    M["outage"] = outage_results(house)
    print("outage", M["outage"]["curves"]["7"])
    M["weather_bin"] = weather_bin(house)
    M["cooling_fit"] = {"balance_c": house.t_bal, "kwh_per_degree_day": house.b_cool}
    (RES / "metrics.json").write_text(json.dumps(M, indent=1))
    WEB.mkdir(parents=True, exist_ok=True)
    (WEB / "metrics.json").write_text(json.dumps(M, separators=(",", ":")))
    print(f"done in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
