"""Load data/hourly.csv, add local calendar fields, and repair the few bad demand readings.

EIA's hourly demand has gaps and the odd spike (a meter feed dropping out reads as a near-zero hour). A reading
is treated as bad when it is missing or not positive, or when it belongs to a run of at most 12 hours that are all
more than 40% away from the median of the same hour over the surrounding week and that starts or ends with a
jump of more than 15% in one hour beyond the change usually seen between those two hours of the day. The jump test keeps real weather extremes: a cold snap moves demand a long way
from last week's, but it ramps up hour by hour, while a meter glitch switches on and off. Bad hours take the value from the same hour a week earlier when that one is good, otherwise they are
interpolated, and their positions are kept in `repaired` so the analysis can report them.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import calendar as C

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Series:
    utc: list[str]
    demand: np.ndarray       # MWh in the hour, repaired
    raw: np.ndarray          # as published, NaN where missing
    fpl: np.ndarray          # FPL's own day-ahead forecast, NaN where missing
    temp: np.ndarray         # observed Miami temperature, °C
    temp_fc: np.ndarray      # GFS forecast made about a day earlier, °C
    date: np.ndarray         # local date ordinal
    hour: np.ndarray         # local hour 0..23
    dow: np.ndarray          # local weekday, Monday = 0
    doy: np.ndarray
    holiday: np.ndarray
    repaired: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.demand)


def _float(s: str) -> float:
    return float(s) if s not in ("", None) else np.nan


def _fill(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaNs (ends held flat)."""
    x = x.copy()
    bad = ~np.isfinite(x)
    if bad.any() and (~bad).any():
        i = np.arange(len(x))
        x[bad] = np.interp(i[bad], i[~bad], x[~bad])
    return x


def _same_hour_median(yy: np.ndarray, days: int) -> np.ndarray:
    n = len(yy)
    shifted = []
    for k in range(-days, days + 1):
        if k == 0:
            continue
        z = np.full(n, np.nan)
        if k > 0:
            z[: -24 * k] = yy[24 * k :]
        else:
            z[-24 * k :] = yy[: 24 * k]
        shifted.append(z)
    S = np.vstack(shifted)
    ok = np.isfinite(S).any(axis=0)
    med = np.full(n, np.nan)
    med[ok] = np.nanmedian(S[:, ok], axis=0)
    return med


def repair(raw: np.ndarray, days: int = 3, tol: float = 0.40, step: float = 0.15, longest: int = 12):
    y = raw.copy()
    bad = ~np.isfinite(y) | (y <= 0)
    yy = np.where(bad, np.nan, y)
    med = _same_hour_median(yy, days)
    with np.errstate(invalid="ignore"):
        cand = np.isfinite(med) & (np.abs(y - med) > tol * med) & ~bad
    n = len(y)
    i = 0
    while i < n:
        if not cand[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and cand[j + 1]:
            j += 1
        # the jump into and out of the run, beyond the usual change between those two hours of the day
        def excess(a, b):
            if a < 0 or b >= n or not (np.isfinite(yy[a]) and np.isfinite(med[a]) and np.isfinite(med[b])):
                return 0.0
            return abs((y[b] - yy[a]) - (med[b] - med[a])) / med[b]

        jumps = [excess(i - 1, i), excess(j, j + 1) if j + 1 < n and np.isfinite(yy[j + 1]) else 0.0]
        if j - i + 1 <= longest and max(jumps) > step:
            bad[i : j + 1] = True
        i = j + 1
    fixed = np.nonzero(bad)[0].tolist()
    y[bad] = np.nan
    for t in fixed:
        if t >= 168 and np.isfinite(y[t - 168]):
            y[t] = y[t - 168]
    return _fill(y), fixed


def load(path: Path | None = None) -> Series:
    path = path or ROOT / "data" / "hourly.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    utc = [r["utc"] for r in rows]
    raw = np.array([_float(r["demand_mwh"]) for r in rows])
    fpl = np.array([_float(r["fpl_dayahead_mwh"]) for r in rows])
    temp = _fill(np.array([_float(r["temp_c"]) for r in rows]))
    temp_fc = np.array([_float(r["temp_fc_c"]) for r in rows])
    # a missing day-earlier forecast falls back to the observed temperature one day before (persistence),
    # never to the observed value itself
    miss = ~np.isfinite(temp_fc)
    lag = np.r_[np.full(24, temp[0]), temp[:-24]]
    temp_fc[miss] = lag[miss]
    demand, fixed = repair(raw)
    loc = C.local_fields(utc)
    return Series(utc, demand, raw, fpl, temp, temp_fc, loc["date"], loc["hour"], loc["dow"], loc["doy"],
                  loc["holiday"].astype(bool), fixed)
