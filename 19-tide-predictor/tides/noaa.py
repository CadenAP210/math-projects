"""NOAA CO-OPS data: hourly water levels, official predictions and published constants.

Every request pins time_zone=gmt, datum=MLLW and units=metric. Mixing time zones or
datums is the classic way to get a tide fit wrong, so nothing here is left to defaults.
"""

from __future__ import annotations

import json
import ssl
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from tides.timeutil import parse_noaa_times

DATA_API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
META_API = "https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations"
DATUM = "MLLW"
APPLICATION = "math_projects_tides"


def _context() -> ssl.SSLContext:
    # python.org builds on macOS ship without system root certificates; certifi fills the gap.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _get_json(url: str, cache: Path | None) -> dict:
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    with urllib.request.urlopen(url, context=_context(), timeout=60) as response:
        payload = json.loads(response.read())
    if "error" in payload:
        raise RuntimeError(f"NOAA: {payload['error'].get('message', payload['error'])}")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix(".part")
        partial.write_text(json.dumps(payload))
        partial.rename(cache)
    return payload


def _datagetter(station: str, product: str, begin: str, end: str, **extra) -> str:
    query = {
        "product": product,
        "application": APPLICATION,
        "station": station,
        "begin_date": begin,
        "end_date": end,
        "datum": DATUM,
        "time_zone": "gmt",
        "units": "metric",
        "format": "json",
        **extra,
    }
    return f"{DATA_API}?{urllib.parse.urlencode(query)}"


def hourly_heights(station: str, year: int, cache_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One calendar year of verified hourly heights on a complete hourly grid, NaN where missing."""
    cache = cache_dir / f"{station}_hourly_{year}.json" if cache_dir else None
    rows = _get_json(_datagetter(station, "hourly_height", f"{year}0101", f"{year}1231"), cache)["data"]
    return to_grid(rows, year)


def predictions(station: str, year: int, cache_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    cache = cache_dir / f"{station}_predictions_{year}.json" if cache_dir else None
    rows = _get_json(_datagetter(station, "predictions", f"{year}0101", f"{year}1231", interval="h"), cache)
    return to_grid(rows["predictions"], year)


def to_grid(rows: list[dict], year: int) -> tuple[np.ndarray, np.ndarray]:
    """Place NOAA rows on every hour of the year, so gaps become explicit NaNs."""
    start = parse_noaa_times([f"{year}-01-01 00:00"])[0]
    end = parse_noaa_times([f"{year + 1}-01-01 00:00"])[0]
    hours = np.arange(start, end, 1.0)
    heights = np.full(len(hours), np.nan)
    good = [r for r in rows if r.get("v") not in (None, "")]
    if good:
        t = parse_noaa_times([r["t"] for r in good])
        index = np.round(t - start).astype(int)
        inside = (index >= 0) & (index < len(hours))
        heights[index[inside]] = np.array([float(r["v"]) for r in good])[inside]
    return hours, heights


def harmonic_constants(station: str, cache_dir: Path | None = None) -> dict[str, tuple[float, float]]:
    """NOAA's published constants as {name: (amplitude m, Greenwich phase lag deg)}."""
    cache = cache_dir / f"{station}_harcon.json" if cache_dir else None
    rows = _get_json(f"{META_API}/{station}/harcon.json?units=metric", cache)["HarmonicConstituents"]
    return {r["name"]: (r["amplitude"], r["phase_GMT"]) for r in rows}


def datums(station: str, cache_dir: Path | None = None) -> dict[str, float]:
    cache = cache_dir / f"{station}_datums.json" if cache_dir else None
    payload = _get_json(f"{META_API}/{station}/datums.json?units=metric", cache)
    return {d["name"]: d["value"] for d in payload["datums"]}


def station_info(station: str, cache_dir: Path | None = None) -> dict:
    cache = cache_dir / f"{station}_station.json" if cache_dir else None
    payload = _get_json(f"{META_API}/{station}.json?expand=details", cache)
    s = payload["stations"][0]
    return {
        "id": s["id"],
        "name": s["name"],
        "state": s.get("state", ""),
        "lat": s["lat"],
        "lng": s["lng"],
        "utc_offset": s.get("timezonecorr"),
        "observes_dst": s.get("observedst"),
    }


def weather(station: str, year: int, cache_dir: Path | None = None) -> dict[str, np.ndarray]:
    """Hourly wind speed (m/s), wind direction (degrees, blowing from) and air pressure (hPa)."""
    def fetch(product):
        cache = cache_dir / f"{station}_{product}_{year}.json" if cache_dir else None
        url = _datagetter(station, product, f"{year}0101", f"{year}1231", interval="h")
        return _get_json(url, cache).get("data", [])

    wind = fetch("wind")
    hours, speed = to_grid([{"t": r["t"], "v": r.get("s", "")} for r in wind], year)
    _, direction = to_grid([{"t": r["t"], "v": r.get("d", "")} for r in wind], year)
    _, pressure = to_grid(fetch("air_pressure"), year)
    return {"hours": hours, "speed": speed, "direction": direction, "pressure": pressure}


def flood_levels(station: str, cache_dir: Path | None = None) -> dict:
    """NWS and NOS flood thresholds, in metres above the station datum (STND)."""
    cache = cache_dir / f"{station}_floodlevels.json" if cache_dir else None
    return _get_json(f"{META_API}/{station}/floodlevels.json?units=metric", cache)
