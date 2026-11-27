"""Walk-forward backtests that can't see the future.

Timeline. R[t] is the return earned during day t (close of t − 1 to close of t). A rebalance at index t is
decided after the close of day t − 1, so the strategy gets R[t − lookback : t] and nothing later; that slice is
handed over as a read-only copy, so a strategy can't reach ahead by accident. The new weights earn R[t]
onward. Between rebalances the weights drift with prices:

    w_i ← w_i (1 + s_i) / (1 + s_p),   s = e^R − 1,  s_p = wᵀs,

and at the next rebalance turnover is Σ|w_new − w_drifted|. Costs of c basis points per unit of turnover are
taken from that day's return.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import covariance as Cv
from . import cvar as CV
from . import frontier as F
from . import qp
from . import riskparity as RP
from . import sharpe as SH

Strategy = Callable[[np.ndarray, dict], np.ndarray]


def month_starts(dates: np.ndarray) -> np.ndarray:
    m = np.array([d[:7] for d in dates])
    return np.flatnonzero(np.r_[True, m[1:] != m[:-1]])


@dataclass
class Result:
    name: str
    start: int
    returns: np.ndarray  # daily simple returns after costs, from index start
    excess: np.ndarray
    rebalance_at: np.ndarray
    weights: np.ndarray  # one row per rebalance
    turnover: np.ndarray
    cost_paid: float
    extra: dict = field(default_factory=dict)

    def summary(self, n_boot: int = 2000, seed: int = 0) -> dict:
        r = self.returns
        years = len(r) / SH.ANNUAL
        wealth = np.cumprod(1 + r)
        peak = np.maximum.accumulate(wealth)
        iv, _ = SH.bootstrap(self.excess, n_boot=n_boot, seed=seed)
        return {
            "name": self.name,
            "cagr": float(wealth[-1] ** (1 / years) - 1),
            "vol": float(r.std(ddof=1) * math.sqrt(SH.ANNUAL)),
            "sharpe": iv.estimate,
            "sharpe_lo": iv.low,
            "sharpe_hi": iv.high,
            "sharpe_se_lo": SH.se_lo(iv.estimate, len(r)),
            "max_drawdown": float((1 - wealth / peak).max()),
            "turnover": float(self.turnover.sum() / years),  # one-way, per year
            "cost_per_year": float(self.cost_paid / years),
            "gross": float(np.abs(self.weights).sum(1).mean()),
            "max_weight": float(np.abs(self.weights).max()),
        }


def run(R: np.ndarray, rf: np.ndarray, dates: np.ndarray, strategy: Strategy, name: str = "", lookback: int = 504,
        cost_bps: float = 10.0, start: int | None = None, rebalance: np.ndarray | None = None) -> Result:
    R = np.asarray(R, float)
    T, n = R.shape
    S = np.expm1(R)
    start = lookback if start is None else start
    reb = month_starts(dates) if rebalance is None else np.asarray(rebalance)
    reb = reb[reb >= start]
    if len(reb) == 0 or reb[0] != start:
        reb = np.r_[start, reb]
    reb_set = set(reb.tolist())
    out = np.empty(T - start)
    w = np.zeros(n)
    W, turns = [], []
    cost_total = 0.0
    ctx: dict = {}
    for t in range(start, T):
        cost = 0.0
        if t in reb_set:
            past = R[t - lookback : t].copy()
            past.setflags(write=False)
            w_new = np.asarray(strategy(past, ctx), float)
            turn = float(np.abs(w_new - w).sum())
            cost = cost_bps / 1e4 * turn
            cost_total += cost
            W.append(w_new)
            turns.append(turn)
            w = w_new
        sp = float(w @ S[t])
        out[t - start] = sp - cost
        gross = 1 + sp
        w = w * (1 + S[t]) / gross if gross > 0 else w
    return Result(name, start, out, out - rf[start:], reb, np.array(W), np.array(turns), cost_total)


# ---------- strategies: each takes the read-only past window (log returns) and a scratch dict ----------


def equal_weight(past, ctx):
    return np.full(past.shape[1], 1 / past.shape[1])


def fixed(weights):
    w = np.asarray(weights, float)
    return lambda past, ctx: w


def gmv(estimator: str = "sample", long_only: bool = False, cap: float | None = None):
    est = Cv.ESTIMATORS[estimator]

    def f(past, ctx):
        S = est(past).cov
        if not long_only and cap is None:
            return F.gmv(S)
        res = qp.portfolio(S * 1e4, lb=0.0 if long_only else -np.inf, ub=np.inf if cap is None else cap)
        return res.x

    return f


def max_sharpe(estimator: str = "sample", cap: float | None = None):
    """Long-only tangency portfolio from the window's own mean returns: maximise μᵀw/√(wᵀΣw) by solving
    min yᵀΣy s.t. μᵀy = 1, y ≥ 0 and scaling w = y/1ᵀy. Returns 1/N if no asset had a positive mean."""
    est = Cv.ESTIMATORS[estimator]

    def f(past, ctx):
        mu = past.mean(0)
        if (mu <= 0).all():
            return equal_weight(past, ctx)
        S = est(past).cov
        n = len(mu)
        C = np.eye(n)
        rhs = np.zeros(n)
        r = qp.solve(2 * S * 1e4, np.zeros(n), mu[:, None] * 1e4, [1.0], C, rhs)
        y = np.maximum(r.x, 0)
        w = y / y.sum()
        if cap is not None:
            w = qp.portfolio(S * 1e4, mu * 252, target=float(mu @ w * 252), lb=0, ub=cap).x if (w > cap).any() else w
        return w

    return f


def risk_parity(estimator: str = "ledoit_wolf"):
    est = Cv.ESTIMATORS[estimator]
    return lambda past, ctx: RP.erc(est(past).cov)[0]


def inverse_vol(past, ctx):
    v = 1 / past.std(0)
    return v / v.sum()


def min_cvar(alpha: float = 0.95):
    return lambda past, ctx: CV.min_cvar(np.expm1(np.asarray(past)), alpha).w


def strategies(tickers: list[str]) -> dict[str, Strategy]:
    n = len(tickers)
    spy = np.zeros(n)
    spy[tickers.index("SPY")] = 1
    sixty = np.zeros(n)
    sixty[tickers.index("SPY")] = 0.6
    sixty[tickers.index("IEF")] = 0.4
    return {
        "SPY": fixed(spy),
        "60/40": fixed(sixty),
        "1/N": equal_weight,
        "Min-var, sample": gmv("sample"),
        "Min-var, Ledoit–Wolf": gmv("ledoit_wolf"),
        "Min-var, LW correlation": gmv("ledoit_wolf_corr"),
        "Min-var, constant corr.": gmv("ledoit_wolf_cc"),
        "Min-var long-only, sample": gmv("sample", long_only=True),
        "Min-var long-only, LW": gmv("ledoit_wolf", long_only=True),
        "Max Sharpe long-only": max_sharpe("ledoit_wolf"),
        "Inverse volatility": inverse_vol,
        "Risk parity": risk_parity(),
        "Min-CVaR 95%": min_cvar(0.95),
    }


def equity_strategies() -> dict[str, Strategy]:
    return {
        "1/N": equal_weight,
        "Min-var, sample": gmv("sample"),
        "Min-var, Ledoit–Wolf": gmv("ledoit_wolf"),
        "Min-var, LW correlation": gmv("ledoit_wolf_corr"),
        "Min-var long-only, LW": gmv("ledoit_wolf", long_only=True),
        "Risk parity": risk_parity(),
    }


def oos_variance_sweep(R: np.ndarray, dates: np.ndarray, lookbacks=(42, 63, 126, 252, 504, 1008), hold: int = 21,
                       estimators=("sample", "ledoit_wolf", "ledoit_wolf_cc"), first: int = 1008):
    """For each month start t ≥ first and each lookback L: fit the unconstrained minimum-variance portfolio on
    R[t − L : t] with each estimator, hold it (without drift, to isolate estimation) for the next `hold` days,
    and record the realised variance. Every lookback is scored on the same months."""
    S = np.expm1(R)
    reb = month_starts(dates)
    reb = reb[(reb >= first) & (reb + hold <= len(R))]
    out = {e: {L: [] for L in lookbacks} for e in estimators}
    shrink = {e: {L: [] for L in lookbacks} for e in estimators}
    for t in reb:
        future = S[t : t + hold]
        for L in lookbacks:
            past = R[t - L : t]
            for e in estimators:
                est = Cv.ESTIMATORS[e](past)
                w = F.gmv(est.cov)
                out[e][L].append(float((future @ w).var(ddof=1) * SH.ANNUAL))
                shrink[e][L].append(est.shrinkage)
    return reb, out, shrink
