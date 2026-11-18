"""Storm surge: what the astronomy can't explain.

The residual (observed minus predicted) is mostly weather. A surge event is a run
of hours where |residual| exceeds a threshold; its peak is the largest excursion.
Runs closer together than ``min_separation`` hours are merged into one storm.
"""

from __future__ import annotations

import numpy as np


def surge_events(hours, residual, threshold: float = 0.15, min_separation: float = 24.0) -> list[dict]:
    hours = np.asarray(hours, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    over = np.isfinite(residual) & (np.abs(residual) >= threshold)
    idx = np.nonzero(over)[0]
    if len(idx) == 0:
        return []

    groups = [[idx[0]]]
    for i in idx[1:]:
        if hours[i] - hours[groups[-1][-1]] <= min_separation:
            groups[-1].append(i)
        else:
            groups.append([i])

    events = []
    for g in groups:
        g = np.array(g)
        peak = g[np.argmax(np.abs(residual[g]))]
        events.append(
            {
                "time": float(hours[peak]),
                "peak": float(residual[peak]),
                "start": float(hours[g[0]]),
                "end": float(hours[g[-1]]),
                "hours_above": int(len(g)),
            }
        )
    return sorted(events, key=lambda e: -abs(e["peak"]))
