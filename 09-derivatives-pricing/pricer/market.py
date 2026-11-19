"""A real option chain: forwards from put-call parity, implied volatilities, a calibration set.

Rates come from the Treasury par yield curve for the same day, interpolated to each expiry.
The forward comes from the options themselves: put-call parity, C - P = DF (F - K), holds for
European options in any model, so F = K + (C - P) / DF at each strike. SPY options are American,
and the early-exercise premium of in-the-money puts distorts C - P away from the money, so only
the six strikes nearest the forward are averaged. (Fitting the slope of C - P against K to get DF
as well was tried first; that premium and the bid-ask noise pushed DF above 1.) Then the dividend
yield is q = r - ln(F / S) / T.

Implied volatilities use the out-of-the-money side only (puts below the forward, calls above):
those are the liquid quotes, and they carry no early-exercise premium to speak of.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pricer import black_scholes as bs

DATA = Path(__file__).resolve().parents[1] / "data"
MAX_SPREAD = 0.25  # relative to mid
MAX_SD = 2.5  # how far from the forward, in standard deviations of ln S_T at 20% vol


@dataclass
class Expiry:
    expiry: str
    T: float
    r: float
    q: float
    forward: float
    strikes: np.ndarray = field(default_factory=lambda: np.array([]))
    vols: np.ndarray = field(default_factory=lambda: np.array([]))
    spreads: np.ndarray = field(default_factory=lambda: np.array([]))  # bid-ask spread in vol points


@dataclass
class Chain:
    as_of: str
    spot: float
    expiries: list

    def quotes(self, max_per_expiry=None, min_T=0.0):
        """(T, K, vol, r, q) tuples, thinned evenly to at most max_per_expiry strikes per expiry."""
        out = []
        for e in self.expiries:
            if e.T < min_T:
                continue
            idx = np.arange(len(e.strikes))
            if max_per_expiry and len(idx) > max_per_expiry:
                idx = np.unique(np.round(np.linspace(0, len(idx) - 1, max_per_expiry)).astype(int))
            out += [(e.T, float(e.strikes[i]), float(e.vols[i]), e.r, e.q) for i in idx]
        return out


def latest_snapshot() -> Path:
    return sorted(DATA.glob("spy_*.csv"))[-1]


def treasury_curve(date: str):
    """(maturities in years, continuously compounded rates) from the saved par yield curve."""
    lines = (DATA / f"treasury_{date}.csv").read_text().splitlines()
    names = [h.strip('"') for h in lines[0].split(",")[1:]]
    values = [float(v) for v in lines[1].split(",")[1:]]
    years = {"Mo": 1 / 12, "Month": 1 / 12, "Yr": 1.0}
    mats, rates = [], []
    for name, y in zip(names, values):
        number, unit = name.split(" ")
        mats.append(float(number) * years[unit])
        rates.append(2 * np.log(1 + y / 200))  # semiannual bond-equivalent yield to continuous
    return np.array(mats), np.array(rates)


def load(path: Path | None = None) -> Chain:
    path = path or latest_snapshot()
    with path.open() as f:
        header = f.readline()
        rows = list(csv.DictReader(f))
    spot = float(header.rsplit("spot", 1)[1])
    as_of = header.split("as of ")[1].split(" ")[0]
    mats, rates = treasury_curve(as_of[:10])
    by_expiry: dict = {}
    for row in rows:
        by_expiry.setdefault((row["expiry"], float(row["T"])), []).append(row)
    expiries = []
    for (name, T), quotes in sorted(by_expiry.items(), key=lambda kv: kv[0][1]):
        e = _expiry(name, T, quotes, spot, float(np.interp(T, mats, rates)))
        if e is not None and len(e.strikes) >= 8:
            expiries.append(e)
    return Chain(as_of, spot, expiries)


def _expiry(name, T, quotes, spot, r):
    calls, puts = {}, {}
    for q in quotes:
        mid = 0.5 * (float(q["bid"]) + float(q["ask"]))
        (calls if q["kind"] == "call" else puts)[float(q["strike"])] = (mid, float(q["bid"]), float(q["ask"]))
    df = np.exp(-r * T)
    both = sorted((k for k in calls if k in puts), key=lambda k: abs(calls[k][0] - puts[k][0]))[:6]
    if len(both) < 3:
        return None
    forward = float(np.mean([k + (calls[k][0] - puts[k][0]) / df for k in both]))
    q = r - np.log(forward / spot) / T
    strikes, vols, spreads = [], [], []
    width = MAX_SD * 0.2 * np.sqrt(T)
    for strike in sorted(set(calls) | set(puts)):
        kind = "put" if strike < forward else "call"
        book = puts if kind == "put" else calls
        if strike not in book or abs(np.log(strike / forward)) > width:
            continue
        mid, bid, ask = book[strike]
        if (ask - bid) / mid > MAX_SPREAD:
            continue
        vol = bs.implied_vol(mid, spot, strike, T, r, q, kind)
        lo, hi = (bs.implied_vol(x, spot, strike, T, r, q, kind) for x in (bid, ask))
        if np.isnan(vol) or np.isnan(lo) or np.isnan(hi):
            continue
        strikes.append(strike)
        vols.append(vol)
        spreads.append(hi - lo)
    return Expiry(name, T, float(r), float(q), float(forward), np.array(strikes), np.array(vols), np.array(spreads))
