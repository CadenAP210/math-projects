"""Local clock time for Florida (US Eastern) and the federal holidays, without zoneinfo.

Pyodide may not ship the time zone database, and the rule has been fixed since 2007: daylight time runs from
2:00 on the second Sunday of March to 2:00 on the first Sunday of November, UTC−4 inside it and UTC−5 outside.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

UTC = dt.timezone.utc


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th given weekday of a month (Mon = 0); n = −1 for the last."""
    if n > 0:
        d = dt.date(year, month, 1)
        d += dt.timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
        return d
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    d = nxt - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def dst_bounds_utc(year: int) -> tuple[dt.datetime, dt.datetime]:
    start = _nth_weekday(year, 3, 6, 2)  # second Sunday of March, 02:00 EST = 07:00 UTC
    end = _nth_weekday(year, 11, 6, 1)   # first Sunday of November, 02:00 EDT = 06:00 UTC
    return (dt.datetime(start.year, start.month, start.day, 7, tzinfo=UTC),
            dt.datetime(end.year, end.month, end.day, 6, tzinfo=UTC))


def to_local(utc: dt.datetime) -> dt.datetime:
    """Naive local wall-clock time for a UTC instant."""
    a, b = dst_bounds_utc(utc.year)
    off = -4 if a <= utc < b else -5
    return (utc + dt.timedelta(hours=off)).replace(tzinfo=None)


def holidays(year: int) -> dict[dt.date, str]:
    """US federal holidays as observed (Saturday ones move to Friday, Sunday ones to Monday), plus the day after
    Thanksgiving, when many offices close."""
    fixed = {
        (1, 1): "New Year's Day", (6, 19): "Juneteenth", (7, 4): "Independence Day",
        (11, 11): "Veterans Day", (12, 25): "Christmas Day",
    }
    out = {}
    for (m, d), name in fixed.items():
        day = dt.date(year, m, d)
        if day.weekday() == 5:
            day -= dt.timedelta(days=1)
        elif day.weekday() == 6:
            day += dt.timedelta(days=1)
        out[day] = name
    out[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    out[_nth_weekday(year, 2, 0, 3)] = "Presidents' Day"
    out[_nth_weekday(year, 5, 0, -1)] = "Memorial Day"
    out[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
    out[_nth_weekday(year, 10, 0, 2)] = "Columbus Day"
    out[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving"
    out[_nth_weekday(year, 11, 3, 4) + dt.timedelta(days=1)] = "Day after Thanksgiving"
    return out


def local_fields(utc_hours: list[str]) -> dict[str, np.ndarray]:
    """For "YYYY-MM-DDTHH" UTC stamps: local date ordinal, hour, weekday, day of year, holiday flag."""
    hol: dict[dt.date, str] = {}
    years: set[int] = set()
    n = len(utc_hours)
    out = {k: np.empty(n, dtype=np.int64) for k in ("date", "hour", "dow", "doy", "holiday")}
    for i, s in enumerate(utc_hours):
        t = dt.datetime(int(s[:4]), int(s[5:7]), int(s[8:10]), int(s[11:13]), tzinfo=UTC)
        loc = to_local(t)
        d = loc.date()
        if d.year not in years:
            years.add(d.year)
            hol.update(holidays(d.year))
        out["date"][i] = d.toordinal()
        out["hour"][i] = loc.hour
        out["dow"][i] = d.weekday()
        out["doy"][i] = d.timetuple().tm_yday
        out["holiday"][i] = d in hol
    return out


def fourier(phase: np.ndarray, period: float, K: int) -> np.ndarray:
    """Columns sin(2πk·phase/period), cos(2πk·phase/period) for k = 1..K."""
    a = 2 * np.pi * np.asarray(phase, float)[:, None] * np.arange(1, K + 1)[None, :] / period
    return np.hstack([np.sin(a), np.cos(a)])
