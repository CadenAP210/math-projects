"""Download hourly electricity demand for Florida Power & Light and Miami temperatures, and write data/hourly.csv.

Demand and FPL's own day-ahead demand forecast come from EIA's hourly electric grid monitor (form EIA-930),
through its public half-year bulk files. Temperatures come from Open-Meteo: the observed 2 m temperature (ERA5 reanalysis, from the
archive API) and the GFS forecast for that hour as it stood one day earlier (previous-runs API). The day-earlier
forecast is the only temperature a day-ahead model is allowed to see.

    python3 scripts/fetch_data.py
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
START, END = dt.date(2022, 1, 1), dt.date(2026, 11, 25)
LAT, LON = 25.77, -80.19  # Miami


def get(url: str, cache: Path | None = None) -> dict:
    # curl rather than urllib: the python.org build on macOS ships without root certificates. A 429 (too many
    # requests) waits a few minutes and retries.
    if cache is not None and cache.exists():
        return json.loads(cache.read_text())
    for attempt in range(12):
        r = subprocess.run(["curl", "-sSfg", "--max-time", "120", url], capture_output=True)
        if r.returncode == 0:
            if cache is not None:
                cache.parent.mkdir(exist_ok=True)
                cache.write_bytes(r.stdout)
            return json.loads(r.stdout)
        wait = 300 if b"429" in r.stderr else 10 * (attempt + 1)
        print(f"  waiting {wait} s ({r.stderr.decode().strip()})")
        time.sleep(wait)
    raise RuntimeError(f"failed: {url}\n{r.stderr.decode()}")


def eia() -> dict[str, dict[str, float]]:
    """FPL rows of EIA's half-year EIA-930 balance files (no API key, unlike the API's rate-limited demo key).

    Each file is about 40 MB for every balancing authority; only FPL's rows are kept, in data/raw/. Hours are
    labelled by the UTC hour they start in (the files give the hour's end).
    """
    out: dict[str, dict[str, float]] = {"D": {}, "DF": {}}
    raw = DATA / "raw"
    raw.mkdir(exist_ok=True)
    for year in range(START.year, END.year + 1):
        for half in ("Jan_Jun", "Jul_Dec"):
            name = f"EIA930_BALANCE_{year}_{half}.csv"
            keep = raw / f"FPL_{year}_{half}.csv"
            if not keep.exists():
                url = f"https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/{name}"
                r = subprocess.run(["curl", "-sSf", "--retry", "3", "--max-time", "900", url], capture_output=True)
                if r.returncode != 0:
                    print(f"  {name}: not available ({r.stderr.decode().strip()})")
                    continue
                lines = r.stdout.decode("utf-8", "replace").splitlines()
                rows = [lines[0]] + [ln for ln in lines[1:] if ln.startswith("FPL,")]
                keep.write_text("\n".join(rows) + "\n")
            with open(keep) as f:
                for row in csv.DictReader(f):
                    end = dt.datetime.strptime(row["UTC Time at End of Hour"], "%m/%d/%Y %I:%M:%S %p")
                    k = (end - dt.timedelta(hours=1)).strftime("%Y-%m-%dT%H")
                    for col, key in (("Demand (MW)", "D"), ("Demand Forecast (MW)", "DF")):
                        v = row[col].replace(",", "").strip()
                        if v:
                            out[key][k] = float(v)
            print(f"  {name}: {len(out['D'])} demand hours so far")
    return out


def meteo() -> tuple[dict[str, float], dict[str, float]]:
    obs, fc = {}, {}
    year = START.year
    while year <= END.year:
        a, b = dt.date(year, 1, 1), min(dt.date(year, 12, 31), END)
        q = f"latitude={LAT}&longitude={LON}&start_date={a}&end_date={b}&timezone=GMT"
        h = get(f"https://archive-api.open-meteo.com/v1/archive?{q}&hourly=temperature_2m")["hourly"]
        obs.update(zip(h["time"], h["temperature_2m"]))
        h = get(f"https://previous-runs-api.open-meteo.com/v1/forecast?{q}&hourly=temperature_2m_previous_day1"
                "&models=gfs_seamless")["hourly"]
        fc.update(zip(h["time"], h["temperature_2m_previous_day1"]))
        print(f"  temperatures {year}")
        year += 1
    key = lambda s: s[:13]  # "2024-01-01T05:00" -> "2024-01-01T05", EIA's format
    return {key(k): v for k, v in obs.items()}, {key(k): v for k, v in fc.items()}


def main() -> None:
    DATA.mkdir(exist_ok=True)
    print("EIA demand")
    e = eia()
    print("Open-Meteo temperatures")
    obs, fc = meteo()
    t, stop = dt.datetime.combine(START, dt.time()), dt.datetime.combine(END, dt.time(23))
    n = 0
    with open(DATA / "hourly.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utc", "demand_mwh", "fpl_dayahead_mwh", "temp_c", "temp_fc_c"])
        while t <= stop:
            k = t.strftime("%Y-%m-%dT%H")
            cell = lambda d: "" if d.get(k) is None else d[k]
            w.writerow([k, cell(e["D"]), cell(e["DF"]), cell(obs), cell(fc)])
            t += dt.timedelta(hours=1)
            n += 1
    print(f"wrote {n} hours to {DATA / 'hourly.csv'}")


if __name__ == "__main__":
    main()
