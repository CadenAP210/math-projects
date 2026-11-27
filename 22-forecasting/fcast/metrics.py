"""Forecast accuracy and interval scores."""

from __future__ import annotations

import numpy as np


def mase_scale(y: np.ndarray, m: int) -> float:
    """In-sample mean absolute error of the seasonal naive forecast y_t ≈ y_{t−m} (Hyndman and Koehler, 2006)."""
    y = np.asarray(y, float)
    d = np.abs(y[m:] - y[:-m])
    return float(np.nanmean(d))


def mase(actual, forecast, scale: float) -> float:
    return float(np.nanmean(np.abs(np.asarray(actual) - np.asarray(forecast))) / scale)


def mape(actual, forecast) -> float:
    a = np.asarray(actual, float)
    return float(np.nanmean(np.abs(a - np.asarray(forecast)) / np.abs(a)))


def rmse(actual, forecast) -> float:
    return float(np.sqrt(np.nanmean((np.asarray(actual) - np.asarray(forecast)) ** 2)))


def coverage(actual, lo, hi) -> float:
    a = np.asarray(actual)
    return float(np.nanmean((a >= lo) & (a <= hi)))


def interval_score(actual, lo, hi, level: float) -> float:
    """Winkler / Gneiting–Raftery interval score: width plus 2/α times how far outside the value fell. Lower is better."""
    a, lo, hi = np.asarray(actual), np.asarray(lo), np.asarray(hi)
    alpha = 1 - level
    s = (hi - lo) + (2 / alpha) * (lo - a) * (a < lo) + (2 / alpha) * (a - hi) * (a > hi)
    return float(np.nanmean(s))


def coverage_interval(hits: np.ndarray, blocks: int = 24) -> tuple[float, float, float]:
    """Coverage with a 95% interval that respects dependence: hits are grouped into blocks (one forecast day each)
    and the spread of block means gives the standard error."""
    h = np.asarray(hits, float)
    n = len(h) // blocks * blocks
    b = h[:n].reshape(-1, blocks).mean(axis=1)
    p = float(h.mean())
    se = float(b.std(ddof=1) / np.sqrt(len(b)))
    return p, p - 1.96 * se, p + 1.96 * se
