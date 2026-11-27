"""Download daily adjusted closes for the 31 tickers and the 3-month T-bill rate, and write data/prices.csv.

Prices come from Yahoo's public chart endpoint (adjusted for splits and dividends), the T-bill rate from FRED
series DTB3. Run once; everything else reads the CSVs this writes.

    python3 scripts/fetch_data.py
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import time
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

TICKERS = {
    # broad equity
    "SPY": "US large caps", "QQQ": "Nasdaq 100", "IWM": "US small caps", "EFA": "Developed ex-US", "EEM": "Emerging markets",
    # bonds
    "TLT": "Treasuries 20y+", "IEF": "Treasuries 7-10y", "SHY": "Treasuries 1-3y", "LQD": "Investment-grade corporates",
    "HYG": "High-yield corporates",
    # real assets
    "GLD": "Gold", "SLV": "Silver", "USO": "Crude oil", "VNQ": "US real estate",
    # sectors
    "XLB": "Materials", "XLE": "Energy", "XLF": "Financials", "XLI": "Industrials", "XLK": "Technology",
    "XLP": "Consumer staples", "XLU": "Utilities", "XLV": "Health care", "XLY": "Consumer discretionary",
    # single stocks
    "AAPL": "Apple", "MSFT": "Microsoft", "JNJ": "Johnson & Johnson", "XOM": "Exxon Mobil", "JPM": "JPMorgan Chase",
    "PG": "Procter & Gamble", "KO": "Coca-Cola", "WMT": "Walmart",
}
START = dt.datetime(2007, 1, 1, tzinfo=dt.timezone.utc)
UA = "Mozilla/5.0 (portfolio-optimizer learning project)"


def get(url: str, agent: str | None = None) -> bytes:
    # curl rather than urllib: the python.org build on macOS ships without root certificates. Yahoo wants a
    # browser-like agent; FRED refuses that one and accepts curl's own.
    cmd = ["curl", "-sSf", "--retry", "3", "--max-time", "60", *(["-A", agent] if agent else []), url]
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def yahoo(ticker: str) -> dict[str, float]:
    p1, p2 = int(START.timestamp()), int(time.time())
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d&events=div,split"
    res = json.loads(get(url, UA))["chart"]["result"][0]
    off = res["meta"]["gmtoffset"]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    out = {}
    for t, a in zip(res["timestamp"], adj):
        if a is not None:
            out[dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date().isoformat()] = a
    return out


def main() -> None:
    DATA.mkdir(exist_ok=True)
    series = {}
    for t in TICKERS:
        series[t] = yahoo(t)
        print(f"{t:5s} {len(series[t]):5d} days  {min(series[t])} .. {max(series[t])}")
        time.sleep(0.5)
    dates = sorted(set.intersection(*(set(s) for s in series.values())))
    with open(DATA / "prices.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", *TICKERS])
        for d in dates:
            w.writerow([d, *(f"{series[t][d]:.6f}" for t in TICKERS)])
    (DATA / "dtb3.csv").write_bytes(get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"))
    with open(DATA / "tickers.json", "w") as f:
        json.dump({"retrieved": dt.date.today().isoformat(), "names": TICKERS}, f, indent=1)
    print(f"{len(dates)} common days, {dates[0]} .. {dates[-1]}")


if __name__ == "__main__":
    main()
