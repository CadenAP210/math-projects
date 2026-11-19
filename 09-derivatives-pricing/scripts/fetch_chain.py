"""Download Cboe's delayed SPY option chain and save a tidy snapshot: python scripts/fetch_chain.py

Cboe publishes 15-minute delayed quotes as public JSON. The snapshot keeps standard SPY options
(not the B1SPY variants) with a live two-sided quote, expiring between 1 week and 2.2 years out,
and writes data/spy_<date>.csv. The calibration reads the CSV, so results don't depend on the network.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

URL = "https://cdn-api.cboe.com/api/global/delayed_quotes/options/SPY.json"
TREASURY = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
            "{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&_format=csv")
DATA = Path(__file__).resolve().parents[1] / "data"
PATTERN = re.compile(r"^SPY(\d{6})([CP])(\d{8})$")


def main(source: str | None = None):
    if source:
        raw = json.loads(Path(source).read_text())
    else:
        request = urllib.request.Request(URL, headers={"User-Agent": "option-pricing-study/0.1"})
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = json.loads(response.read())
    stamp = datetime.strptime(raw["timestamp"], "%Y-%m-%d %H:%M:%S")
    data = raw["data"]
    # The feed's current price can be an after-hours print; the option quotes are from the close.
    spot = float(data["close"])
    # Quotes are as of the last trade; expiries settle at the 4 pm close of their date.
    as_of = datetime.fromisoformat(data["last_trade_time"])
    rows = []
    for o in data["options"]:
        m = PATTERN.match(o["option"])
        if not m or o["bid"] <= 0 or o["ask"] <= o["bid"]:
            continue
        expiry = datetime.strptime(m.group(1), "%y%m%d").replace(hour=16)
        days = (expiry - as_of).total_seconds() / 86400
        if not 7 <= days <= 800:
            continue
        rows.append({"expiry": expiry.date().isoformat(), "T": round(days / 365.0, 6),
                     "kind": "call" if m.group(2) == "C" else "put", "strike": int(m.group(3)) / 1000,
                     "bid": o["bid"], "ask": o["ask"], "open_interest": int(o["open_interest"])})
    DATA.mkdir(exist_ok=True)
    out = DATA / f"spy_{as_of.date().isoformat()}.csv"
    with out.open("w", newline="") as f:
        f.write(f"# SPY options, Cboe delayed quotes, as of {as_of.isoformat()} (published {stamp}), spot {spot}\n")
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["T"], r["strike"], r["kind"])))
    print(f"{len(rows)} quotes, {len({r['expiry'] for r in rows})} expiries -> {out}")
    if not source:
        save_treasury(as_of)


def save_treasury(as_of: datetime):
    """The Treasury par yield curve for the same day: the risk-free rates the calibration discounts at."""
    request = urllib.request.Request(TREASURY.format(year=as_of.year), headers={"User-Agent": "option-pricing-study/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        lines = response.read().decode().splitlines()
    day = as_of.strftime("%m/%d/%Y")
    row = next(line for line in lines if line.startswith(day))
    (DATA / f"treasury_{as_of.date().isoformat()}.csv").write_text(lines[0] + "\n" + row + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
