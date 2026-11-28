"""Net present value, payback and their uncertainty.

NPV = −C₀ + Σ_{y=1..N} (S_y − O_y) / (1 + r)^y, where S_y is the bill saving in year y, O_y the upkeep
(including a battery replacement if the battery wears out inside the horizon), and r the discount rate: the
return the money would have earned elsewhere. Savings in year y are the year-one saving with that year's
weather, grown by electricity price escalation and shrunk by panel degradation:

    S_y = S(weather_y) · (1 + g)^(y−1) · (1 − δ)^(y−1)

Payback is the first year in which cumulative undiscounted savings reach the installed cost (interpolated
within the year). The uncertainty range comes from Monte Carlo: each draw picks installed costs and a price
escalation rate from their ranges and, for every year of the horizon, a weather year from the 25 on record.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Costs:
    pv_per_w: tuple[float, float] = (2.12, 2.71)       # $/W installed, Florida 2026 (EnergySage, SolarReviews)
    battery_per_kwh: tuple[float, float] = (820.0, 1110.0)  # $/kWh installed, Florida 2026 (EnergySage)
    escalation: tuple[float, float] = (0.01, 0.04)     # yearly electricity price growth
    discount: float = 0.05
    years: int = 25
    degradation: float = 0.005                          # panel output lost per year
    battery_life: int = 15                              # years until the battery is replaced
    battery_replacement_frac: float = 0.6               # replacement cost as a share of today's (prices fall)
    om_per_kw_year: float = 15.0                        # inverter reserve and upkeep, $/kW-DC per year


def cash_flows(capex: float, savings: np.ndarray, om: np.ndarray) -> np.ndarray:
    return np.concatenate([[-capex], savings - om])


def npv(flows: np.ndarray, rate: float) -> float:
    y = np.arange(len(flows))
    return float((flows / (1.0 + rate) ** y).sum())


def payback(capex: float, net: np.ndarray) -> float:
    """Years until cumulative net savings repay capex; inf if never within the horizon."""
    cum = np.cumsum(net)
    k = np.flatnonzero(cum >= capex)
    if not len(k):
        return float("inf")
    i = int(k[0])
    prev = cum[i - 1] if i else 0.0
    return i + (capex - prev) / max(net[i], 1e-12)


def irr(flows: np.ndarray) -> float:
    """Internal rate of return by bisection on NPV(r) = 0 (NPV falls monotonically in r for an investment)."""
    lo, hi = -0.99, 1.0
    if npv(flows, lo) * npv(flows, hi) > 0:
        return float("nan")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if npv(flows, mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def evaluate(dc_kw: float, bat_kwh: float, yearly_savings: np.ndarray, costs: Costs, pv_cost_per_w: float,
             bat_cost_per_kwh: float, escalation: float, weather_draw: np.ndarray) -> dict:
    """One scenario. yearly_savings[w] is the year-one saving under weather year w; weather_draw picks one
    per year of the horizon."""
    capex = dc_kw * 1000.0 * pv_cost_per_w + bat_kwh * bat_cost_per_kwh
    y = np.arange(costs.years)
    s = yearly_savings[weather_draw] * (1 + escalation) ** y * (1 - costs.degradation) ** y
    om = np.full(costs.years, costs.om_per_kw_year * dc_kw)
    if bat_kwh > 0 and costs.battery_life < costs.years:
        om[costs.battery_life] += bat_kwh * bat_cost_per_kwh * costs.battery_replacement_frac
    flows = cash_flows(capex, s, om)
    return {"capex": capex, "npv": npv(flows, costs.discount), "payback": payback(capex, s - om),
            "irr": irr(flows), "savings": s, "flows": flows}


def monte_carlo(dc_kw: float, bat_kwh: float, yearly_savings: np.ndarray, costs: Costs = Costs(),
                n: int = 4000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    W = len(yearly_savings)
    out = {"npv": np.empty(n), "payback": np.empty(n), "irr": np.empty(n), "capex": np.empty(n)}
    for i in range(n):
        r = evaluate(dc_kw, bat_kwh, yearly_savings, costs,
                     rng.uniform(*costs.pv_per_w), rng.uniform(*costs.battery_per_kwh),
                     rng.uniform(*costs.escalation), rng.integers(0, W, costs.years))
        for k in out:
            out[k][i] = r[k]
    q = lambda a: [float(np.quantile(a, p)) for p in (0.1, 0.5, 0.9)]  # noqa: E731
    return {"npv_q": q(out["npv"]), "payback_q": q(out["payback"]), "irr_q": q(out["irr"]),
            "p_positive": float((out["npv"] > 0).mean()), "draws": out}
