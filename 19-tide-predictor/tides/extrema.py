"""High and low tides: the roots of dh/dt."""

from __future__ import annotations

import numpy as np

from tides.harmonic import TideModel

BISECTION_STEPS = 40


def find_extrema(model: TideModel, start: float, end: float, step: float = 0.1) -> list[tuple[float, float, str]]:
    """Return (time in hours, height, 'H' or 'L') for every extremum in [start, end].

    dh/dt is sampled every ``step`` hours (6 minutes by default, finer than any
    pair of real turning points). Each sign change brackets one root, and all
    brackets are refined together by bisection, which cannot jump out of its bracket.
    """
    t = np.arange(start - step, end + 2 * step, step)
    d = model.derivative(t)
    i = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    lo, hi = t[i].copy(), t[i + 1].copy()
    rising = d[i] > 0  # rising before the root means a high

    for _ in range(BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        same = (model.derivative(mid) > 0) == rising
        lo = np.where(same, mid, lo)
        hi = np.where(same, hi, mid)

    roots = 0.5 * (lo + hi)
    keep = (roots >= start) & (roots <= end)
    roots, rising = roots[keep], rising[keep]
    heights = model.predict(roots) if len(roots) else np.array([])
    return [(float(r), float(h), "H" if up else "L") for r, h, up in zip(roots, heights, rising)]
