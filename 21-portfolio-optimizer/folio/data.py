"""Prices in, log returns out, with the dates kept alongside so nothing gets misaligned.

Return i is the log change from the close of day i to the close of day i + 1, so it is labelled with date
i + 1, the day it becomes known. A decision made after the close of day t may use returns 0 .. t - 1 and earns
return t onwards. backtest.py enforces that split.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Market:
    dates: np.ndarray  # date of each return (the day it is known), ISO strings
    tickers: list[str]
    names: dict[str, str]
    R: np.ndarray  # T x n daily log returns
    rf: np.ndarray  # T daily risk-free simple return earned over the same day

    @property
    def simple(self) -> np.ndarray:
        return np.expm1(self.R)


def read_prices(path: Path | str = DATA / "prices.csv"):
    with open(path) as f:
        rows = list(csv.reader(f))
    tickers = rows[0][1:]
    dates = np.array([r[0] for r in rows[1:]])
    P = np.array([[float(x) for x in r[1:]] for r in rows[1:]])
    return dates, tickers, P


def log_returns(P: np.ndarray) -> np.ndarray:
    return np.diff(np.log(P), axis=0)


def read_tbill(dates: np.ndarray, path: Path | str = DATA / "dtb3.csv") -> np.ndarray:
    """Daily risk-free return for each return date. DTB3 is the 3-month bill's annual discount rate in percent.
    The rate quoted on the previous trading day applies to the next day's holding (no peeking), and
    missing quotes (holidays, '.') carry the last known value forward."""
    quotes = {}
    with open(path) as f:
        for row in csv.reader(f):
            if row and row[1] not in (".", "", "DTB3"):
                quotes[row[0]] = float(row[1])
    keys = sorted(quotes)
    out = np.empty(len(dates))
    j, last = 0, quotes[keys[0]]
    for i, d in enumerate(dates):
        # quote strictly before the return's date
        while j < len(keys) and keys[j] < d:
            last = quotes[keys[j]]
            j += 1
        out[i] = last / 100 / 252
    return out


def load(path: Path | str = DATA) -> Market:
    path = Path(path)
    dates, tickers, P = read_prices(path / "prices.csv")
    rd = dates[1:]
    names = json.loads((path / "tickers.json").read_text())["names"] if (path / "tickers.json").exists() else {}
    return Market(rd, tickers, names, log_returns(P), read_tbill(rd, path / "dtb3.csv"))
