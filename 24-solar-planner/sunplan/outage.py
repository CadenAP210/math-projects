"""How big a battery keeps the essentials running after a hurricane.

With the grid down, the house runs as an island: solar first serves the load, any surplus charges the battery,
and any shortfall is drawn from it until it reaches empty. Without prices or a grid there is nothing to trade
off, and this greedy rule is optimal: serving load now never costs anything later, because energy left in the
battery is only useful for the same purpose, and charging is limited only by the surplus.

The critical load is ResStock's refrigerator, freezer, lighting, plug loads and fans (about 18 kWh a day for the
average Miami house, peaking at night), with air conditioning optional. Every outage starts with the battery
full, since storms come with days of warning, and begins on a day in August to October of the weather record, so
the solar input is what the panels would really have seen in hurricane season, cloudy spells included.
"""

from __future__ import annotations

import numpy as np


def island(pv_kwh, load_kwh, capacity: float, power: float, eta_c: float = 0.95, eta_d: float = 0.95,
           soc0: float | None = None):
    """Hourly islanded operation. Returns served and unserved load (kWh per hour) and state of charge."""
    pv_kwh, load_kwh = np.asarray(pv_kwh, float), np.asarray(load_kwh, float)
    n = len(pv_kwh)
    soc = capacity if soc0 is None else soc0
    served = np.zeros(n)
    unserved = np.zeros(n)
    socs = np.zeros(n)
    for t in range(n):
        net = pv_kwh[t] - load_kwh[t]
        if net >= 0:
            soc = min(soc + min(net, power) * eta_c, capacity)
            served[t] = load_kwh[t]
        else:
            need = -net
            give = min(need, power, soc * eta_d)
            soc -= give / eta_d
            served[t] = load_kwh[t] - (need - give)
            unserved[t] = need - give
        socs[t] = soc
    return served, unserved, socs


def survival(starts, pv_year: dict, load_year: dict, capacity: float, power: float, days: int = 7):
    """For each outage start (year, hour index), the fraction of critical load served over the outage and
    whether it was served in full."""
    frac, full = [], []
    for y, i in starts:
        p = pv_year[y][i : i + 24 * days]
        l_ = load_year[y][i : i + 24 * days]
        if len(p) < 24 * days:
            continue
        s, u, _ = island(p, l_, capacity, power)
        frac.append(s.sum() / l_.sum())
        full.append(u.sum() < 1e-6)
    return np.array(frac), np.array(full)
