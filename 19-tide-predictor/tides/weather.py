"""Storm surge from local wind and pressure.

What the tide model can't explain is mostly weather, acting through two mechanisms:

    inverse barometer   low pressure lets the sea bulge up, about 1 cm per hPa in theory
    wind setup          wind stress τ ∝ |U|U piles water against the coast

The ocean responds with memory, so each forcing also enters through causal
exponential filters with several time constants. The surge is then linear in the
filtered forcings, and fitting it is another least-squares problem solved by QR:

    surge(t) = β₀ + Σⱼ βⱼ · (filtered forcing)ⱼ(t)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tides.linalg import solve_least_squares

STRESS_TAUS = (6.0, 24.0, 72.0)  # hours
PRESSURE_TAUS = (0.0, 24.0)  # 0 = instantaneous
REFERENCE_PRESSURE = 1013.25  # hPa


def wind_components(speed, direction_from):
    """Meteorological wind (speed, direction it blows from, degrees) to (east, north) velocity."""
    rad = np.radians(np.asarray(direction_from, dtype=np.float64))
    speed = np.asarray(speed, dtype=np.float64)
    return -speed * np.sin(rad), -speed * np.cos(rad)


def ewma(x, tau: float) -> np.ndarray:
    """Causal exponential filter with time constant ``tau`` hours on an hourly series.

    It starts from zero (like the ocean before a storm) and holds its state through
    NaN gaps, decaying nothing while data is missing.
    """
    x = np.asarray(x, dtype=np.float64)
    if tau <= 0:
        return x.copy()
    a = 1.0 - np.exp(-1.0 / tau)
    out = np.empty_like(x)
    state = 0.0
    for i, v in enumerate(x):
        if np.isfinite(v):
            state += a * (v - state)
        out[i] = state
    return out


@dataclass
class SurgeModel:
    coefficients: np.ndarray | None
    explained: float = float("nan")  # fraction of residual variance explained on the training data
    rms_before: float = float("nan")
    rms_after: float = float("nan")
    n_obs: int = 0
    taus: tuple = field(default=(STRESS_TAUS, PRESSURE_TAUS))

    def feature_names(self) -> list[str]:
        stress, pressure = self.taus
        names = ["intercept"]
        names += [("pressure" if t == 0 else f"pressure {t:g} h") for t in pressure]
        for t in stress:
            names += [f"east stress {t:g} h", f"north stress {t:g} h"]
        return names

    def coefficient(self, name: str) -> float:
        return float(self.coefficients[self.feature_names().index(name)])

    def features(self, speed, direction, pressure) -> np.ndarray:
        """Design matrix; rows are NaN where an input is missing."""
        stress_taus, pressure_taus = self.taus
        east, north = wind_components(speed, direction)
        magnitude = np.hypot(east, north)
        tau_e, tau_n = magnitude * east, magnitude * north  # m²/s², proportional to stress
        dp = np.asarray(pressure, dtype=np.float64) - REFERENCE_PRESSURE
        cols = [np.ones(len(dp))]
        cols += [ewma(dp, t) for t in pressure_taus]
        for t in stress_taus:
            cols += [ewma(tau_e, t), ewma(tau_n, t)]
        x = np.column_stack(cols)
        missing = ~(np.isfinite(dp) & np.isfinite(east))
        x[missing] = np.nan
        return x

    @classmethod
    def fit(cls, residual, speed=None, direction=None, pressure=None, features=None) -> SurgeModel:
        """Pass ``features`` (from a previous ``features()`` call) to skip recomputing the filters."""
        model = cls(coefficients=None)
        x = features if features is not None else model.features(speed, direction, pressure)
        r = np.asarray(residual, dtype=np.float64)
        ok = np.isfinite(r) & np.isfinite(x).all(axis=1)
        beta = solve_least_squares(x[ok], r[ok])
        after = r[ok] - x[ok] @ beta
        model.coefficients = beta
        model.n_obs = int(ok.sum())
        model.rms_before = float(np.sqrt(np.mean((r[ok] - r[ok].mean()) ** 2)))
        model.rms_after = float(np.sqrt(np.mean(after**2)))
        model.explained = 1.0 - model.rms_after**2 / model.rms_before**2
        return model

    def predict(self, speed, direction, pressure) -> np.ndarray:
        return self.features(speed, direction, pressure) @ self.coefficients

    def steady_state(self, speed: float, direction: float, pressure: float, hours: float) -> float:
        """Surge after constant conditions have held for ``hours``, starting from calm.

        A unit step through ewma reaches 1 − (1 − a)^n after n hourly steps, with a = 1 − e^(−1/τ),
        which is exactly 1 − e^(−n/τ).
        """
        n = max(1, int(round(hours)))
        stress_taus, pressure_taus = self.taus
        east, north = wind_components(speed, direction)
        mag = np.hypot(east, north)
        dp = pressure - REFERENCE_PRESSURE

        def gain(tau):
            return 1.0 if tau <= 0 else 1.0 - np.exp(-n / tau)

        row = [1.0] + [dp * gain(t) for t in pressure_taus]
        for t in stress_taus:
            row += [mag * east * gain(t), mag * north * gain(t)]
        return float(np.dot(row, self.coefficients))

    def to_dict(self) -> dict:
        return {
            "names": self.feature_names(),
            "coefficients": [float(c) for c in self.coefficients],
            "explained": self.explained,
            "rms_before": self.rms_before,
            "rms_after": self.rms_after,
            "n_obs": self.n_obs,
        }
