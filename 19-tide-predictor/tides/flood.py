"""Flood alerts: predicted water level against NOAA's flood thresholds.

NOAA publishes NWS minor, moderate and major flood levels relative to the station
datum (STND). Everything here works in metres above MLLW, so they are converted once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tides.extrema import find_extrema
from tides.harmonic import TideModel

NEAR_MARGIN = 0.10  # metres below minor that still earns a heads-up


@dataclass(frozen=True)
class FloodLevels:
    minor: float
    moderate: float
    major: float

    @classmethod
    def from_noaa(cls, raw: dict, datums: dict) -> FloodLevels:
        shift = datums["MLLW"] - datums.get("STND", 0.0)
        return cls(
            minor=raw["nws_minor"] - shift,
            moderate=raw["nws_moderate"] - shift,
            major=raw["nws_major"] - shift,
        )

    def to_dict(self) -> dict:
        return {"minor": self.minor, "moderate": self.moderate, "major": self.major, "near": self.minor - NEAR_MARGIN}


def classify(height: float, levels: FloodLevels) -> str:
    if height >= levels.major:
        return "major"
    if height >= levels.moderate:
        return "moderate"
    if height >= levels.minor:
        return "minor"
    if height >= levels.minor - NEAR_MARGIN:
        return "near"
    return "none"


def upcoming_alerts(tide: TideModel, start: float, hours: float, levels: FloodLevels, surge: float = 0.0) -> list[dict]:
    """Each high tide in the window, raised by ``surge`` metres, with its flood level."""
    out = []
    for t, h, kind in find_extrema(tide, start, start + hours):
        if kind != "H":
            continue
        total = h + surge
        out.append({"time": t, "tide": h, "surge": surge, "height": total, "level": classify(total, levels)})
    return out


def score_alerts(hours, observed, predicted, threshold: float) -> dict:
    """Day-by-day verification: did the prediction cross the threshold on the days the gauge did?"""
    hours = np.asarray(hours, dtype=np.float64)
    day = np.floor(hours / 24).astype(np.int64)
    obs_days = set(day[np.asarray(observed) >= threshold])
    pred_days = set(day[np.asarray(predicted) >= threshold])
    hits = len(obs_days & pred_days)
    misses = len(obs_days - pred_days)
    false_alarms = len(pred_days - obs_days)
    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "probability_of_detection": hits / (hits + misses) if hits + misses else float("nan"),
        "false_alarm_ratio": false_alarms / (hits + false_alarms) if hits + false_alarms else float("nan"),
    }


def daily_persistence(hours, residual, window: float = 24.0) -> np.ndarray:
    """For each hour, the mean residual over the ``window`` hours before its UTC day began.

    This is what a forecaster knows at midnight: the sea has been running high or low
    lately, and slow anomalies (warm water, remote winds, the Gulf Stream) persist for days.
    """
    hours = np.asarray(hours, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    day_start = np.floor(hours / 24) * 24
    out = np.zeros(len(hours))
    for start in np.unique(day_start):
        past = residual[(hours >= start - window) & (hours < start)]
        past = past[np.isfinite(past)]
        out[day_start == start] = past.mean() if len(past) else 0.0
    return out
