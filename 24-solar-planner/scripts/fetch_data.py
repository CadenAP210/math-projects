"""Download everything the planner uses into data/.

  NASA POWER hourly weather (irradiance, temperature, wind), one file per site and year, UTC hours:
      data/raw/power_{site}_{year}.json, then data/weather_{site}.csv
  NREL PVDAQ systems 10723 (8.64 kW facing west at 18°) and 11242 (11.7 kW almost flat), two home systems in
  Davie, Florida that report daily AC energy through PVOutput.org:
      data/pvdaq_{id}.csv and data/pvdaq_{id}_metadata.json
  NREL ResStock (AMY 2018) average Miami-Dade single-family detached house, 15-minute electricity by end use:
      data/load_miami.csv (hourly, kWh per house, total plus the end uses that matter for outage backup)
(The NOAA reference values in tests/ come from scripts/noaa_reference.mjs, which evaluates NOAA's calculator in
its own web page in headless Chrome.)

    python3 scripts/fetch_data.py
"""

from __future__ import annotations

import csv
import io
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"

SITES = {
    # A Miami single-family house: the coordinates are a neighbourhood point, not any particular address.
    "miami": (25.75, -80.33, range(2001, 2026)),
    # Between the two PVDAQ systems' published locations (26.056 N 80.364 W and 26.055 N 80.316 W).
    "davie": (26.055, -80.34, range(2017, 2025)),
}
POWER_PARAMS = [
    "ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF",
    "CLRSKY_SFC_SW_DWN", "CLRSKY_SFC_SW_DNI", "CLRSKY_SFC_SW_DIFF",
    "T2M", "WS10M",
]
PVDAQ_SYSTEMS = (10723, 11242)
PVDAQ = "https://oedi-data-lake.s3.amazonaws.com/pvdaq/csv"
RESSTOCK = (
    "https://oedi-data-lake.s3.amazonaws.com/nrel-pds-building-stock/end-use-load-profiles-for-us-building-stock/"
    "2021/resstock_amy2018_release_1/timeseries_aggregates/by_county/state=FL/g1200860-single-family_detached.csv"
)
# End uses kept running in an outage (no air conditioning, water heating, laundry or pool).
CRITICAL = ["refrigerator", "extra_refrigerator", "freezer", "interior_lighting", "plug_loads", "ceiling_fan",
            "fans_cooling"]


def curl(url: str, timeout: int = 300) -> bytes:
    # curl rather than urllib: the python.org build on macOS ships without root certificates.
    for attempt in range(6):
        r = subprocess.run(["curl", "-sSfg", "--max-time", str(timeout), url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        print(f"  retry {attempt + 1}: {r.stderr.decode().strip()}")
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def power() -> None:
    for site, (lat, lon, years) in SITES.items():
        rows: dict[str, dict[str, float]] = {}
        for y in years:
            f = RAW / f"power_{site}_{y}.json"
            if not f.exists():
                url = (
                    "https://power.larc.nasa.gov/api/temporal/hourly/point?parameters=" + ",".join(POWER_PARAMS)
                    + f"&community=RE&longitude={lon}&latitude={lat}&start={y}0101&end={y}1231"
                    "&format=JSON&time-standard=UTC"
                )
                print("POWER", site, y)
                f.write_bytes(curl(url))
                time.sleep(2)
            par = json.loads(f.read_text())["properties"]["parameter"]
            for p in POWER_PARAMS:
                for k, v in par[p].items():
                    rows.setdefault(k, {})[p] = v
        out = DATA / f"weather_{site}.csv"
        with out.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["utc"] + [p.lower() for p in POWER_PARAMS])
            for k in sorted(rows):
                stamp = f"{k[:4]}-{k[4:6]}-{k[6:8]}T{k[8:10]}:00Z"
                w.writerow([stamp] + [rows[k].get(p, -999.0) for p in POWER_PARAMS])
        print(f"wrote {len(rows)} hours to data/{out.name}")


def pvdaq() -> None:
    for sid in PVDAQ_SYSTEMS:
        meta = json.loads(curl(f"{PVDAQ}/system_metadata/{sid}_system_metadata.json"))
        (DATA / f"pvdaq_{sid}_metadata.json").write_text(json.dumps(meta, indent=1))
        days = []
        listing = curl(f"https://oedi-data-lake.s3.amazonaws.com/?list-type=2&prefix=pvdaq/csv/pvdata/system_id={sid}/").decode()
        for key in [s.split("</Key>")[0] for s in listing.split("<Key>")[1:]]:
            text = curl(f"https://oedi-data-lake.s3.amazonaws.com/{key}").decode()
            for r in csv.DictReader(io.StringIO(text)):
                col = next(k for k in r if k.startswith("ac_energy") and k.endswith("daily_sum"))
                if r[col]:
                    days.append((r[""], r[col]))
        with (DATA / f"pvdaq_{sid}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["date", "ac_kwh"])
            w.writerows(sorted(days))
        print(f"wrote {len(days)} days to data/pvdaq_{sid}.csv")


def resstock() -> None:
    f = RAW / "resstock_miami_sfd.csv"
    if not f.exists():
        f.write_bytes(curl(RESSTOCK, timeout=900))
    hourly: dict[str, list[float]] = {}
    with f.open() as fh:
        for r in csv.DictReader(fh):
            n = float(r["units_represented"])
            # Timestamps are the end of each 15-minute interval in local standard time (EST all year), so the
            # interval ending 01:00 belongs to the hour starting 00:00.
            ts = r["timestamp"]
            day, hm = ts.split(" ")
            hh, mm = int(hm[:2]), int(hm[3:5])
            minute = hh * 60 + mm - 15
            key = (day, minute // 60) if minute >= 0 else None
            if key is None:
                continue  # 2018-01-01 00:00 closes the last interval of 2017's run; ResStock wraps it
            k = f"{key[0]}T{key[1]:02d}"
            tot = float(r["out.electricity.total.energy_consumption"]) / n
            crit = sum(float(r.get(f"out.electricity.{c}.energy_consumption", 0) or 0) for c in CRITICAL) / n
            cool = float(r["out.electricity.cooling.energy_consumption"]) / n
            acc = hourly.setdefault(k, [0.0, 0.0, 0.0])
            acc[0] += tot
            acc[1] += crit
            acc[2] += cool
    with (DATA / "load_miami.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["est_hour_start", "total_kwh", "critical_kwh", "cooling_kwh"])
        for k in sorted(hourly):
            if k.startswith("2018"):
                w.writerow([k] + [f"{v:.5f}" for v in hourly[k]])
    print(f"wrote {sum(1 for k in hourly if k.startswith('2018'))} hours to data/load_miami.csv")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    pvdaq()
    resstock()
    power()
