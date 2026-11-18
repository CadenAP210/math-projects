"""Time is always hours since 1970-01-01 00:00 UTC, as float64.

One continuous UTC axis avoids the time-zone and daylight-saving mistakes that
the classic way to get tide analysis wrong. Local time only appears at display.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

EPOCH = np.datetime64("1970-01-01T00:00:00", "s")
UNIX_EPOCH_JD = 2440587.5
J2000_JD = 2451545.0
HOURS_PER_CENTURY = 36525 * 24


def parse_noaa_times(stamps: Iterable[str]) -> np.ndarray:
    """Parse NOAA's 'YYYY-MM-DD HH:MM' GMT stamps into hours since the epoch."""
    moments = np.array([s.replace(" ", "T") for s in stamps], dtype="datetime64[s]")
    return (moments - EPOCH).astype(np.float64) / 3600.0


def to_datetime64(hours) -> np.ndarray:
    return EPOCH + np.round(np.asarray(hours, dtype=np.float64) * 3600).astype("timedelta64[s]")


def julian_centuries(hours) -> np.ndarray:
    """Julian centuries since J2000, the time argument of the lunar and solar theories."""
    jd = np.asarray(hours, dtype=np.float64) / 24.0 + UNIX_EPOCH_JD
    return (jd - J2000_JD) / 36525.0
