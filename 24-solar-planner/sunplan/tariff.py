"""Florida Power & Light residential rates (effective January 2026) and Florida net metering.

RS-1, the standard rate, is tiered on monthly kWh. Every charge is in ¢/kWh except the base charge:

                        base energy   conservation  capacity  environmental  storm  fuel    transition   total
    first 1,000 kWh        7.865         0.148       0.052       0.345       0.995  2.893    −0.040    12.258
    above 1,000 kWh        8.865         0.148       0.052       0.345       0.995  3.893    −0.040    14.258

plus a $10.52 monthly base charge and a $30 minimum bill. Taxes and franchise fees (about 8.6% in Miami-Dade)
are left out, so every dollar figure here is before tax.

RTR-1, the optional time-of-use rider, keeps all of RS-1 and adds 14.636¢ (14.410 base + 0.226 fuel) to each
on-peak kWh and subtracts 6.255¢ (6.157 + 0.098) from each off-peak kWh. On-peak hours (tariff sheet 8.203):

    November to March   weekdays 6–10 a.m. and 6–10 p.m. ET, except Thanksgiving, Christmas and New Year's Day
    April to October    weekdays noon to 9 p.m. ET, except Memorial Day, Independence Day and Labor Day

So an on-peak kWh costs 26.9¢ (28.9¢ above 1,000 kWh) and an off-peak one 6.0¢ (8.0¢), a 20.9¢ spread.

Net metering (Florida rule 25-6.065): exported kWh offset imported kWh within the month; a month with more
export than import carries the excess forward as kWh credit, and at the end of the year leftover credit is paid
at FPL's as-available energy rate (COG-1), taken here as 3¢/kWh. Under RTR-1 the netting is done separately for
on- and off-peak kWh before the rider's charges apply.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

UTC = dt.timezone.utc


@dataclass(frozen=True)
class Tariff:
    name: str
    tier1: float = 0.12258          # $/kWh for the first tier_kwh each month
    tier2: float = 0.14258          # $/kWh above that
    tier_kwh: float = 1000.0
    base: float = 10.52             # $/month
    minimum: float = 30.0           # $/month minimum bill
    on_adder: float = 0.0           # $/kWh added to net on-peak kWh (RTR-1)
    off_adder: float = 0.0          # $/kWh added to net off-peak kWh (RTR-1, negative)
    year_end_credit: float = 0.03   # $/kWh paid for unused credit at the end of December
    tou: bool = False
    netting: bool = True            # False: no netting, every exported kWh is paid export_rate
    export_rate: float = 0.03


RS1 = Tariff("RS-1 standard")
RTR1 = Tariff("RS-1 with RTR-1 time of use", on_adder=0.14636, off_adder=-0.06255, tou=True)
# A rule many states have moved to, for comparison: export is no longer netted against import but paid at the
# utility's avoided cost (here COG-1's 3¢), as under California's 2023 net billing tariff.
NET_BILLING = Tariff("RS-1, exports paid 3¢ (net billing)", netting=False)
TARIFFS = {"rs1": RS1, "rtr1": RTR1, "netbill": NET_BILLING}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    if n > 0:
        d = dt.date(year, month, 1)
        return d + dt.timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
    d = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def dst_bounds_utc(year: int) -> tuple[float, float]:
    """US daylight time since 2007: 02:00 local on the second Sunday of March to 02:00 on the first Sunday of
    November. Returned as UNIX seconds for Eastern time (07:00 and 06:00 UTC)."""
    a = _nth_weekday(year, 3, 6, 2)
    b = _nth_weekday(year, 11, 6, 1)
    return (dt.datetime(a.year, a.month, a.day, 7, tzinfo=UTC).timestamp(),
            dt.datetime(b.year, b.month, b.day, 6, tzinfo=UTC).timestamp())


def utc_offset_hours(unix_seconds) -> np.ndarray:
    t = np.asarray(unix_seconds, dtype=float)
    off = np.full(t.shape, -5.0)
    if not t.size:
        return off
    y0 = dt.datetime.fromtimestamp(float(t.min()), UTC).year
    y1 = dt.datetime.fromtimestamp(float(t.max()), UTC).year
    for y in range(y0, y1 + 1):
        a, b = dst_bounds_utc(y)
        off[(t >= a) & (t < b)] = -4.0
    return off


def local_fields(unix_seconds) -> dict[str, np.ndarray]:
    """Eastern wall-clock fields for UTC instants: year, month, day, hour, weekday (Mon = 0), and a month key."""
    t = np.asarray(unix_seconds, dtype=float)
    loc = t + utc_offset_hours(t) * 3600.0
    days = np.floor(loc / 86400.0).astype(np.int64)
    hour = ((loc - days * 86400.0) // 3600).astype(np.int64)
    # Civil date from days since 1970 (Howard Hinnant's algorithm), vectorized.
    z = days + 719468
    era = np.floor_divide(z, 146097)
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    day = doy - (153 * mp + 2) // 5 + 1
    month = np.where(mp < 10, mp + 3, mp - 9)
    year = yoe + era * 400 + (month <= 2)
    dow = (days + 3) % 7  # 1970-01-01 was a Thursday
    return {"year": year, "month": month, "day": day, "hour": hour, "dow": dow, "days": days,
            "month_key": year * 12 + month - 1}


def on_peak(unix_seconds) -> np.ndarray:
    """RTR-1 on-peak flag for each hour (by the hour's starting instant)."""
    f = local_fields(unix_seconds)
    winter = (f["month"] >= 11) | (f["month"] <= 3)
    h = f["hour"]
    weekday = f["dow"] < 5
    win = ((h >= 6) & (h < 10)) | ((h >= 18) & (h < 22))
    summ = (h >= 12) & (h < 21)
    flag = weekday & np.where(winter, win, summ)
    years = np.unique(f["year"])
    excluded = set()
    for y in years:
        y = int(y)
        excluded |= {dt.date(y, 1, 1), dt.date(y, 12, 25), _nth_weekday(y, 11, 3, 4),  # winter holidays
                     _nth_weekday(y, 5, 0, -1), dt.date(y, 7, 4), _nth_weekday(y, 9, 0, 1)}
    ex_days = np.array([(d - dt.date(1970, 1, 1)).days for d in excluded])
    return flag & ~np.isin(f["days"], ex_days)


def monthly_bill(imp, exp, unix_seconds, tariff: Tariff, carry0: float = 0.0, year_end: bool = True) -> dict:
    """Bills for each calendar month in the series, from hourly grid import and export (kWh ≥ 0).

    Returns per-month arrays (month key, net kWh, billed kWh, credit carried out, energy charge, TOU
    adjustment, total) and the sum. A partial first or last month is billed as if it were a full month."""
    imp, exp = np.asarray(imp, dtype=float), np.asarray(exp, dtype=float)
    f = local_fields(unix_seconds)
    keys = np.unique(f["month_key"])
    on = on_peak(unix_seconds) if tariff.tou else np.zeros(len(imp), bool)
    carry = carry0
    rows = []
    for k in keys:
        m = f["month_key"] == k
        if not tariff.netting:
            billed = imp[m].sum()
            export_credit = exp[m].sum() * tariff.export_rate
            net = billed - exp[m].sum()
            carry_out = 0.0
        else:
            net = imp[m].sum() - exp[m].sum()
            avail = net - carry
            billed = max(avail, 0.0)
            carry_out = max(-avail, 0.0)
            export_credit = 0.0
        t1 = min(billed, tariff.tier_kwh)
        energy = t1 * tariff.tier1 + (billed - t1) * tariff.tier2
        tou = 0.0
        if tariff.tou:
            n_on = imp[m & on].sum() - exp[m & on].sum()
            n_off = imp[m & ~on].sum() - exp[m & ~on].sum()
            tou = tariff.on_adder * max(n_on, 0.0) + tariff.off_adder * max(n_off, 0.0)
        total = max(tariff.base + energy + tou - export_credit, tariff.minimum)
        month = int(k % 12) + 1
        if year_end and month == 12 and carry_out > 0:
            total -= carry_out * tariff.year_end_credit
            carry_out = 0.0
        rows.append((int(k), net, billed, carry_out, energy, tou, total))
        carry = carry_out
    a = np.array(rows)
    return {"month_key": a[:, 0].astype(int), "net": a[:, 1], "billed": a[:, 2], "carry": a[:, 3],
            "energy": a[:, 4], "tou": a[:, 5], "total": a[:, 6], "sum": float(a[:, 6].sum())}
