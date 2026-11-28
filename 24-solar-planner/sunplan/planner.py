"""Putting the pieces together for one house: a year of weather, the house's load, solar output, and bills.

The load is NREL ResStock's average single-family detached house in Miami-Dade County, modelled on 2018
weather (18,400 kWh a year). Other weather years reuse its hourly shape but rescale air conditioning day by day:
daily cooling energy is fitted against the day's mean temperature (a hinge, zero below the balance point,
linear above), and each day's cooling hours are multiplied by fitted(this year's day) / fitted(2018's day).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, replace

import numpy as np

from . import data, dispatch, irradiance, pv, tariff

UTC = dt.timezone.utc


@dataclass
class Site:
    name: str = "miami"
    lat: float = 25.75
    lon: float = -80.33


def year_hours(year: int) -> np.ndarray:
    """UTC starts of the hours of a calendar year in Eastern Standard Time (the ResStock clock)."""
    t0 = dt.datetime(year, 1, 1, 5, tzinfo=UTC).timestamp()
    t1 = dt.datetime(year + 1, 1, 1, 5, tzinfo=UTC).timestamp()
    return np.arange(t0, t1, 3600.0)


def slice_weather(w: dict, unix: np.ndarray) -> dict:
    idx = np.searchsorted(w["unix"], unix)
    if idx.max() >= len(w["unix"]) or not np.array_equal(w["unix"][idx], unix):
        raise ValueError("weather does not cover the requested hours")
    return {k: v[idx] for k, v in w.items()}


def cooling_fit(load: dict, w2018: dict) -> tuple[float, float]:
    """Hinge fit cooling_day = b · max(T_day − T₀, 0), T₀ chosen by grid search over 10–26 °C (least squares in b)."""
    cool = load["cooling"].reshape(-1, 24).sum(1)
    temp = w2018["t2m"].reshape(-1, 24).mean(1)
    best = None
    for t0 in np.arange(10.0, 26.01, 0.25):
        x = np.maximum(temp - t0, 0.0)
        b = float(x @ cool / max(x @ x, 1e-12))
        sse = float(((cool - b * x) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, t0, b)
    return best[1], best[2]


class House:
    """Weather, load and solar for every available year at one site."""

    def __init__(self, site: Site = Site(), weather: dict | None = None, load: dict | None = None):
        self.site = site
        self.w = weather if weather is not None else data.weather(site.name)
        self.load18 = load if load is not None else data.load()
        self.years = sorted({dt.datetime.fromtimestamp(t, UTC).year for t in self.w["unix"][::24]})
        self.years = [y for y in self.years if dt.datetime(y + 1, 1, 1, 5, tzinfo=UTC).timestamp() <= self.w["unix"][-1] + 3600]
        w18 = slice_weather(self.w, year_hours(2018))
        self.t_bal, self.b_cool = cooling_fit(self.load18, w18)
        self._t18 = w18["t2m"].reshape(-1, 24).mean(1)
        self._geom: dict = {}

    def weather(self, year: int) -> dict:
        return slice_weather(self.w, year_hours(year))

    def load(self, year: int, kind: str = "total") -> np.ndarray:
        """Hourly kWh for that weather year. Leap years repeat 28 February."""
        n = len(year_hours(year))
        idx = np.arange(n)
        if n == 8784:
            idx = np.where(idx < 59 * 24, idx, idx - 24)
        base = self.load18[kind][idx]
        if kind == "critical":
            return base
        cool = self.load18["cooling"][idx]
        t_year = self.weather(year)["t2m"].reshape(-1, 24).mean(1)
        t_ref = self._t18[idx[::24] // 24]
        f = lambda t: self.b_cool * np.maximum(t - self.t_bal, 0.0) + 1e-3  # noqa: E731
        ratio = np.clip(f(t_year) / f(t_ref), 0.0, 3.0)
        adj = cool * (np.repeat(ratio, 24) - 1.0)
        return base + adj if kind == "total" else cool + adj

    def geometry(self, year: int, tilt: float, azimuth: float) -> dict:
        key = (year, round(tilt, 3), round(azimuth, 3))
        if key not in self._geom:
            if len(self._geom) > 64:
                self._geom.clear()
            self._geom[key] = irradiance.hourly_geometry(year_hours(year), self.site.lat, self.site.lon, tilt, azimuth)
        return self._geom[key]

    def solar(self, year: int, system: pv.System, **kw) -> dict:
        return pv.simulate(self.weather(year), self.geometry(year, system.tilt, system.azimuth), system, **kw)


def no_battery_flows(pv_kwh: np.ndarray, load: np.ndarray) -> dict:
    return {"grid": np.maximum(load - pv_kwh, 0.0), "export": np.maximum(pv_kwh - load, 0.0)}


def annual(house: House, year: int, system: pv.System | None, battery: dispatch.Battery | None,
           tar: tariff.Tariff, solver: str = "ipm", pv_kwh: np.ndarray | None = None) -> dict:
    """Bill for one weather year: no solar (system None), solar only, or solar plus an optimally run battery."""
    unix = year_hours(year)
    load = house.load(year)
    if system is None and battery is None:
        b = tariff.monthly_bill(load, np.zeros_like(load), unix, tar)
        return {"bill": b["sum"], "months": b, "pv": 0.0, "load": float(load.sum())}
    if pv_kwh is None:
        pv_kwh = house.solar(year, system)["ac_kwh"] if system is not None else np.zeros_like(load)
    if battery is None or battery.capacity_kwh <= 0:
        f = no_battery_flows(pv_kwh, load)
    else:
        f = dispatch.run_year(unix, pv_kwh, load, battery, tar, solver=solver)
    b = tariff.monthly_bill(f["grid"], f["export"], unix, tar)
    return {"bill": b["sum"], "months": b, "flows": f, "pv": float(pv_kwh.sum()), "load": float(load.sum()),
            "self_consumed": float((pv_kwh - f["export"]).sum())}


def with_orientation(system: pv.System, tilt: float, azimuth: float) -> pv.System:
    return replace(system, tilt=tilt, azimuth=azimuth)
