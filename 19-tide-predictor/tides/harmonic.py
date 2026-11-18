"""Harmonic analysis: fit and evaluate h(t) = Z₀ + Σ fᵢ Hᵢ cos(Vᵢ(t) + uᵢ(t) − κᵢ).

Expanding the cosine,

    fH cos(V + u − κ) = f(H cos κ)·cos(V + u) + f(H sin κ)·sin(V + u),

shows the model is linear in aᵢ = Hᵢ cos κᵢ and bᵢ = Hᵢ sin κᵢ, with known columns
f cos(V + u) and f sin(V + u). So fitting is one linear least-squares solve, after
which Hᵢ = √(aᵢ² + bᵢ²) and κᵢ = atan2(bᵢ, aᵢ). κ comes out as a Greenwich (GMT)
phase lag, the same quantity NOAA publishes as phase_GMT.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from tides.astro import CONSTITUENTS, equilibrium
from tides.linalg import solve_least_squares


@dataclass
class TideModel:
    z0: float
    names: list[str]
    amplitude: dict[str, float]
    phase: dict[str, float]
    rms: float = float("nan")
    n_obs: int = 0
    span_hours: float = 0.0
    dropped: list[tuple[str, str]] = field(default_factory=list)

    @classmethod
    def from_constants(cls, z0: float, constants: dict[str, tuple[float, float]]) -> TideModel:
        """Build a model from published constants {name: (amplitude, Greenwich phase in degrees)}."""
        names = list(constants)
        return cls(
            z0=z0,
            names=names,
            amplitude={n: constants[n][0] for n in names},
            phase={n: constants[n][1] for n in names},
        )

    def _terms(self, hours):
        hours = np.atleast_1d(np.asarray(hours, dtype=np.float64))
        vu, f = equilibrium(self.names, hours)
        amp = np.array([self.amplitude[n] for n in self.names])
        kappa = np.array([self.phase[n] for n in self.names])
        return np.radians(vu - kappa), f * amp

    def predict(self, hours) -> np.ndarray:
        angle, scale = self._terms(hours)
        return self.z0 + (scale * np.cos(angle)).sum(axis=1)

    def components(self, hours) -> np.ndarray:
        """Each constituent's contribution, shaped (len(hours), len(names))."""
        angle, scale = self._terms(hours)
        return scale * np.cos(angle)

    def derivative(self, hours) -> np.ndarray:
        """dh/dt in metres per hour. f and u change over years, so their derivatives are negligible."""
        angle, scale = self._terms(hours)
        omega = np.radians([CONSTITUENTS[n].speed for n in self.names])
        return -(scale * omega * np.sin(angle)).sum(axis=1)


def fit(hours, heights, names: Sequence[str]) -> TideModel:
    """Least-squares fit of a mean level and the named constituents. NaN heights are skipped."""
    hours = np.asarray(hours, dtype=np.float64)
    heights = np.asarray(heights, dtype=np.float64)
    ok = np.isfinite(heights)
    t, h = hours[ok], heights[ok]
    names = list(names)

    vu, f = equilibrium(names, t)
    angle = np.radians(vu)
    design = np.empty((len(t), 1 + 2 * len(names)))
    design[:, 0] = 1.0
    design[:, 1::2] = f * np.cos(angle)
    design[:, 2::2] = f * np.sin(angle)

    x = solve_least_squares(design, h)
    a, b = x[1::2], x[2::2]
    residual = h - design @ x
    return TideModel(
        z0=float(x[0]),
        names=names,
        amplitude={n: float(v) for n, v in zip(names, np.hypot(a, b))},
        phase={n: float(v) for n, v in zip(names, np.degrees(np.arctan2(b, a)) % 360.0)},
        rms=float(np.sqrt(np.mean(residual**2))),
        n_obs=int(ok.sum()),
        span_hours=float(t.max() - t.min()) if len(t) else 0.0,
    )


def rayleigh_select(
    names: Sequence[str], duration_hours: float, resolution: float = 1.0
) -> tuple[list[str], list[tuple[str, str]]]:
    """Keep constituents a record of this length can separate, in priority order.

    Two frequencies are separable when they drift apart by at least one full cycle
    over the record: |ω₁ − ω₂|·L ≥ 360°·R. The mean level counts as frequency zero.
    Returns (kept, dropped), where dropped pairs each name with what it collides with.
    """
    kept: list[str] = []
    dropped: list[tuple[str, str]] = []
    need = 360.0 * resolution
    for name in names:
        speed = CONSTITUENTS[name].speed
        if speed * duration_hours < need:
            dropped.append((name, "Z0"))
            continue
        clash = next((k for k in kept if abs(CONSTITUENTS[k].speed - speed) * duration_hours < need), None)
        if clash is None:
            kept.append(name)
        else:
            dropped.append((name, clash))
    return kept, dropped


def fit_auto(hours, heights, names: Sequence[str] | None = None, resolution: float = 1.0) -> TideModel:
    """Fit every constituent the record's length can resolve (Rayleigh criterion)."""
    hours = np.asarray(hours, dtype=np.float64)
    ok = np.isfinite(np.asarray(heights, dtype=np.float64))
    span = float(hours[ok].max() - hours[ok].min())
    kept, dropped = rayleigh_select(list(names or CONSTITUENTS), span, resolution)
    model = fit(hours, heights, kept)
    model.dropped = dropped
    return model
