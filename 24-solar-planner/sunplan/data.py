"""Loading the downloaded data (see scripts/fetch_data.py)."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UTC = dt.timezone.utc

SITES = {"miami": (25.75, -80.33), "davie": (26.055, -80.34)}


def _unix(stamp: str) -> float:
    return dt.datetime(int(stamp[:4]), int(stamp[5:7]), int(stamp[8:10]), int(stamp[11:13]), tzinfo=UTC).timestamp()


def weather(site: str, path: Path | None = None) -> dict[str, np.ndarray]:
    """Hourly NASA POWER data. Each value is the average over the UTC hour that starts at 'unix'. Irradiance
    in W/m², temperature at 2 m in °C, wind at 10 m in m/s. Missing values (−999) are filled from the same
    hour a day earlier."""
    path = path or DATA / f"weather_{site}.csv"
    with open(path) as fh:
        r = csv.reader(fh)
        head = next(r)
        rows = list(r)
    out = {"unix": np.array([_unix(x[0]) for x in rows])}
    names = {"allsky_sfc_sw_dwn": "ghi", "allsky_sfc_sw_dni": "dni", "allsky_sfc_sw_diff": "dhi",
             "clrsky_sfc_sw_dwn": "clr_ghi", "clrsky_sfc_sw_dni": "clr_dni", "clrsky_sfc_sw_diff": "clr_dhi",
             "t2m": "t2m", "ws10m": "ws10m"}
    for j, h in enumerate(head[1:], start=1):
        v = np.array([float(x[j]) for x in rows])
        bad = v < -900
        for i in np.flatnonzero(bad):
            v[i] = v[i - 24] if i >= 24 else 0.0
        out[names[h]] = v
    for k in ("ghi", "dni", "dhi", "clr_ghi", "clr_dni", "clr_dhi"):
        out[k] = np.maximum(out[k], 0.0)
    return out


def pvdaq(system_id: int) -> tuple[list[str], np.ndarray]:
    with open(DATA / f"pvdaq_{system_id}.csv") as fh:
        r = csv.reader(fh)
        next(r)
        rows = list(r)
    return [x[0] for x in rows], np.array([float(x[1]) for x in rows])


def load() -> dict[str, np.ndarray]:
    """ResStock 2018 average Miami-Dade single-family house: hour-starting stamps in EST (UTC−5 all year), and
    kWh in each hour for the whole house, for the end uses kept on in an outage, and for air conditioning."""
    with open(DATA / "load_miami.csv") as fh:
        r = csv.reader(fh)
        next(r)
        rows = list(r)
    return {"est": [x[0] for x in rows], "total": np.array([float(x[1]) for x in rows]),
            "critical": np.array([float(x[2]) for x in rows]), "cooling": np.array([float(x[3]) for x in rows])}
