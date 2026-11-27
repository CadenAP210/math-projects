"""The web page's entry points. Each takes and returns plain JSON-friendly values.

The market (31 price series and the T-bill rate) is loaded once and kept here. Windows are chosen by the index
of the decision day: a window ending at index t uses returns t − lookback .. t − 1, and anything the page
calls "what happened next" starts at t.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from folio import backtest as B
from folio import blacklitterman as BL
from folio import covariance as Cv
from folio import cvar as CV
from folio import data
from folio import dist
from folio import frontier as F
from folio import qp
from folio import risk
from folio import riskparity as RP
from folio import sharpe as SH
from folio import stats as ST

_m = None
ANNUAL = 252


def _market():
    global _m
    if _m is None:
        _m = data.load()
    return _m


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return round(x, 8) if math.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def _window(end: int | None, lookback: int):
    m = _market()
    T = len(m.R)
    end = T if end is None else int(min(max(end, lookback), T))
    return end, m.R[end - lookback : end]


def warm():
    t0 = time.perf_counter()
    m = _market()
    months = B.month_starts(m.dates)
    return {"tickers": m.tickers, "names": m.names, "first": m.dates[0], "last": m.dates[-1], "T": len(m.R),
            "months": months.tolist(), "month_dates": [m.dates[i] for i in months], "ms": _ms(t0)}


# ---------------------------------------------------------------- Plate I: fat tails
def tails(ticker: str = "SPY", bins: int = 81):
    t0 = time.perf_counter()
    m = _market()
    x = m.R[:, m.tickers.index(ticker)]
    mo = ST.moments(x)
    f = ST.fit_t(x)
    z = (x - x.mean()) / x.std(ddof=1)
    edges = np.linspace(-8, 8, bins + 1)
    counts, _ = np.histogram(np.clip(z, -8, 8), edges)
    mid = (edges[1:] + edges[:-1]) / 2
    width = edges[1] - edges[0]
    T = len(x)
    # t density of the standardised data: t(ν) scaled to the fitted scale, shifted by the fitted location
    sd = x.std(ddof=1)
    zt = (mid * sd + x.mean() - f.loc) / f.scale
    t_curve = dist.t_pdf(zt, f.nu) * sd / f.scale * T * width
    n_curve = dist.norm_pdf(mid) * T * width
    worst = int(np.argmin(z))
    best = int(np.argmax(z))
    return {
        "ticker": ticker, "name": m.names.get(ticker, ticker), "T": T,
        "mid": mid, "counts": counts, "normal": n_curve, "t": t_curve,
        "moments": {"sd": mo.sd * math.sqrt(ANNUAL), "skew": mo.skew, "exkurt": mo.exkurt, "jb": mo.jb, "jb_p": mo.jb_p},
        "fit": {"nu": f.nu, "loc": f.loc, "scale": f.scale, "dll": f.loglik - ST.normal_loglik(x)},
        "tails": ST.tail_counts(x, (3, 4, 5, 6)),
        "qq": ST.qq(x, 160, nu=max(f.nu, 2.05)),
        "worst": {"date": m.dates[worst], "ret": float(np.expm1(x[worst])), "z": float(z[worst])},
        "best": {"date": m.dates[best], "ret": float(np.expm1(x[best])), "z": float(z[best])},
        "ms": _ms(t0),
    }


# ---------------------------------------------------------------- Plate II: the frontier
def frontier(end: int | None = None, lookback: int = 504, estimator: str = "sample", target: float | None = None,
             long_only: bool = True, points: int = 28, ahead: int = 252):
    t0 = time.perf_counter()
    m = _market()
    end, W = _window(end, lookback)
    mu = W.mean(0) * ANNUAL
    S = Cv.ESTIMATORS[estimator](W).cov * ANNUAL
    fr = F.frontier(S, mu)
    rf = float(m.rf[end - lookback : end].mean() * ANNUAL)
    vols = np.sqrt(np.diag(S))
    top = float(mu.max())
    # short sales allowed: the parabola, from the GMV return out to beyond the best single asset
    rs = np.linspace(fr.gmv_return - 0.6 * (top - fr.gmv_return), top + 0.6 * (top - fr.gmv_return), 60)
    ls = [[float(math.sqrt(fr.variance(r))), float(r)] for r in rs]
    lo = []
    gmv_lo = qp.portfolio(S, mu, None)
    r_lo0 = float(mu @ gmv_lo.x)
    for r in np.linspace(r_lo0, top, points):
        q = qp.portfolio(S, mu, float(min(r, top - 1e-12)))
        if q.status == "optimal":
            lo.append([float(math.sqrt(max(q.objective, 0))), float(mu @ q.x)])
    if target is None:
        target = (fr.gmv_return + top) / 2
    if long_only:
        target = float(min(max(target, r_lo0), top - 1e-9))
        q = qp.portfolio(S, mu, target)
        w = q.x
        lam = float(q.multipliers[1]) / 2 if q.status == "optimal" else None
        gam = float(q.multipliers[0]) / 2 if q.status == "optimal" else None
        n_active = len([k for k in q.active if k >= 2])
    else:
        w = fr.weights(target)
        lam, gam = fr.multipliers(target)
        n_active = 0
    wt = fr.tangency(rf)
    # what the same weights did over the following year (held without rebalancing)
    after = None
    if end + 20 <= len(m.R):
        Rn = m.simple[end : end + ahead]
        wealth = (w * np.cumprod(1 + Rn, axis=0)).sum(1)
        daily = np.diff(np.r_[1.0, wealth]) / np.r_[1.0, wealth[:-1]]
        after = {"days": len(daily), "vol": float(daily.std(ddof=1) * math.sqrt(ANNUAL)),
                 "ret": float(wealth[-1] ** (ANNUAL / len(daily)) - 1), "start": m.dates[end], "end": m.dates[end + len(daily) - 1]}
    pv = float(math.sqrt(max(w @ S @ w, 0)))
    return {
        "window": [m.dates[end - lookback], m.dates[end - 1]], "end": end, "rf": rf,
        "assets": [[float(v), float(r)] for v, r in zip(vols, mu)],
        "longshort": ls, "longonly": lo,
        "gmv": [float(math.sqrt(1 / fr.A)), fr.gmv_return],
        "tangency": [float(math.sqrt(wt @ S @ wt)), float(mu @ wt)], "max_sharpe": fr.max_sharpe(rf),
        "abcd": [fr.A, fr.B, fr.C, fr.D],
        "target": target, "w": w, "point": [pv, float(mu @ w)], "lambda": lam, "gamma": gam,
        "active_bounds": n_active, "holdings": int((np.abs(w) > 1e-6).sum()), "gross": float(np.abs(w).sum()),
        "rc": F.risk_contributions(w, S) if long_only else None,
        "after": after, "ms": _ms(t0),
    }


# ---------------------------------------------------------------- Plate III: covariance error
def covariance(end: int | None = None, lookback: int = 504):
    t0 = time.perf_counter()
    m = _market()
    end, W = _window(end, lookback)
    n = W.shape[1]
    Cs = Cv.correlation(Cv.sample(W).cov)
    ev = np.sort(np.linalg.eigvalsh(Cs))[::-1]
    q = n / lookback
    lo, hi = Cv.mp_edges(q)
    xs = np.linspace(max(lo * 0.9, 1e-4), hi * 1.1, 120)
    out = {}
    for e in ("ledoit_wolf", "ledoit_wolf_corr", "ledoit_wolf_cc"):
        est = Cv.ESTIMATORS[e](W)
        ce = np.sort(np.linalg.eigvalsh(Cv.correlation(est.cov)))[::-1]
        out[e] = {"shrinkage": est.shrinkage, "eigen": ce, "cond": float(np.linalg.cond(est.cov))}
    rng = np.random.default_rng(0)
    shuffled = np.column_stack([rng.permutation(W[:, j]) for j in range(n)])
    ev_shuf = np.sort(np.linalg.eigvalsh(Cv.correlation(Cv.sample(shuffled).cov)))[::-1]
    Sd = np.diag(Cv.sample(W).cov) * ANNUAL
    return {
        "window": [m.dates[end - lookback], m.dates[end - 1]], "q": q, "mp": [lo, hi],
        "mp_x": xs, "mp_y": Cv.mp_density(xs, q), "eigen": ev, "eigen_shuffled": ev_shuf,
        "corr": np.round(Cs, 3), "corr_shrunk": np.round(Cv.correlation(Cv.ledoit_wolf_cc(W).cov), 3),
        "cond_sample": float(np.linalg.cond(Cv.sample(W).cov)), "estimators": out,
        "vol_range": [float(np.sqrt(Sd.min())), float(np.sqrt(Sd.max()))],
        "ms": _ms(t0),
    }


# ---------------------------------------------------------------- Plate IV: VaR
def _portfolio_returns(portfolio: str):
    m = _market()
    n = len(m.tickers)
    if portfolio in m.tickers:
        return m.simple[:, m.tickers.index(portfolio)]
    w = np.zeros(n)
    if portfolio == "60/40":
        w[m.tickers.index("SPY")], w[m.tickers.index("IEF")] = 0.6, 0.4
    else:
        w[:] = 1 / n
    return m.simple @ w


def var(portfolio: str = "SPY", method: str = "historical", alpha: float = 0.99, window: int = 500):
    t0 = time.perf_counter()
    m = _market()
    r = _portfolio_returns(portfolio)
    s, v, c = risk.rolling_var(r, alpha, window, method)
    rr = r[s:]
    bt = risk.backtest(rr, v, alpha)
    hits = np.flatnonzero(-rr > v)
    by_year = {}
    for i in range(len(rr)):
        y = m.dates[s + i][:4]
        e = by_year.setdefault(y, [0, 0])
        e[0] += 1
        e[1] += int(-rr[i] > v[i])
    es_ratio = float((-rr[hits]).mean() / c[hits].mean()) if len(hits) else None
    zone_series = None
    if abs(alpha - 0.99) < 1e-9 and len(rr) >= 250:
        zone_series = np.convolve((-rr > v).astype(int), np.ones(250, int), "valid")[::5]
    return {
        "portfolio": portfolio, "method": method, "alpha": alpha, "window": window, "start": s,
        "dates": [m.dates[s + i] for i in range(0, len(rr), 5)], "first": m.dates[s], "last": m.dates[-1],
        "loss": np.round(-rr, 5), "var": np.round(v, 5), "cvar": np.round(c, 5), "hits": hits,
        "backtest": bt.__dict__, "by_year": [[y, a, b] for y, (a, b) in sorted(by_year.items())],
        "es_ratio": es_ratio, "zones": zone_series, "ms": _ms(t0),
    }


def var_today(portfolio: str = "1/N", alpha: float = 0.99, window: int = 500, sims: int = 40000):
    """Every method on the latest window, for one portfolio."""
    t0 = time.perf_counter()
    m = _market()
    r = _portfolio_returns(portfolio)[-window:]
    n = len(m.tickers)
    if portfolio in m.tickers:
        w = np.zeros(n)
        w[m.tickers.index(portfolio)] = 1
    elif portfolio == "60/40":
        w = np.zeros(n)
        w[m.tickers.index("SPY")], w[m.tickers.index("IEF")] = 0.6, 0.4
    else:
        w = np.full(n, 1 / n)
    f = ST.fit_t(r)
    sig = risk.ewma_sigma(_portfolio_returns(portfolio))[-1]
    z = dist.norm_ppf(alpha)
    rows = {
        "historical": risk.historical(r, alpha),
        "normal": risk.normal(r, alpha),
        "student_t": risk.student_t(r, alpha, f),
        "ewma": (float(sig * z), float(sig * dist.norm_pdf(z) / (1 - alpha))),
        "mc_normal": risk.monte_carlo(m.R[-window:], w, alpha, sims, "normal"),
        "mc_t": risk.monte_carlo(m.R[-window:], w, alpha, sims, "t", nu=max(f.nu, 2.5)),
        "cornish_fisher": (risk.cornish_fisher(r, alpha), None),
    }
    return {"portfolio": portfolio, "alpha": alpha, "date": m.dates[-1], "nu": f.nu, "rows": rows, "ms": _ms(t0)}


# ---------------------------------------------------------------- Plate V: walk-forward backtest
CHEAP = ("SPY", "60/40", "1/N", "Min-var, sample", "Min-var, Ledoit–Wolf", "Min-var, LW correlation", "Min-var, constant corr.",
         "Min-var long-only, sample", "Min-var long-only, LW", "Max Sharpe long-only", "Inverse volatility", "Risk parity")


def backtest(names: list | None = None, lookback: int = 504, cost_bps: float = 10.0, every: int = 1, n_boot: int = 1000,
             lookahead: int = 0):
    """Run the cheap strategies live. `every` rebalances every k-th month. `lookahead` > 0 deliberately breaks the
    rule by letting each window run that many days into the future (the weights are then applied to the real
    returns), to show what the bug looks like."""
    t0 = time.perf_counter()
    m = _market()
    st = B.strategies(m.tickers)
    names = [n for n in (names or CHEAP) if n in st and n in CHEAP]
    reb = B.month_starts(m.dates)
    reb = reb[reb >= lookback][::max(1, int(every))]
    start = lookback  # the same first day as scripts/analyze.py, so the default run reproduces its numbers
    week = None
    out = {}
    for name in names:
        f = st[name]
        if lookahead:
            R_shift = np.vstack([m.R[lookahead:], np.zeros((lookahead, m.R.shape[1]))])
            ws = B.run(R_shift, m.rf, m.dates, f, name, lookback, cost_bps, start, reb).weights
            it = iter(range(len(ws)))
            f = lambda past, ctx, ws=ws, it=it: ws[next(it)]  # noqa: E731
        r = B.run(m.R, m.rf, m.dates, f, name, lookback, cost_bps, start, reb)
        s = r.summary(n_boot=n_boot)
        if week is None:
            week = np.arange(0, len(r.returns), 5)
        out[name] = {"summary": s, "wealth": np.round(np.cumprod(1 + r.returns)[week], 5)}
    return {"names": names, "start": m.dates[start], "dates": [m.dates[start + i] for i in week], "series": out,
            "lookback": lookback, "cost_bps": cost_bps, "every": every, "lookahead": lookahead,
            "years": float((len(m.R) - start) / ANNUAL), "ms": _ms(t0)}


def sharpe_boot(name: str = "1/N", block: float = 21.0, n_boot: int = 2000, lookback: int = 504, cost_bps: float = 10.0):
    t0 = time.perf_counter()
    m = _market()
    st = B.strategies(m.tickers)
    r = B.run(m.R, m.rf, m.dates, st[name], name, lookback, cost_bps)
    iv, srs = SH.bootstrap(r.excess, n_boot, float(block))
    edges = np.linspace(-1.0, 2.5, 71)
    counts, _ = np.histogram(np.clip(srs, -1.0, 2.5), edges)
    se_lo = SH.se_lo(iv.estimate, len(r.excess))
    base = B.run(m.R, m.rf, m.dates, st["1/N"], "1/N", lookback, cost_bps).excess if name != "1/N" else None
    diff = None
    if base is not None:
        d, p = SH.bootstrap_difference(r.excess, base, n_boot, float(block))
        diff = {"diff": d.estimate, "low": d.low, "high": d.high, "p": p}
    return {"name": name, "block": block, "sharpe": iv.estimate, "low": iv.low, "high": iv.high, "se_boot": iv.se,
            "se_lo": se_lo, "se_mertens": SH.se_mertens(r.excess), "edges": edges, "counts": counts,
            "years": len(r.excess) / ANNUAL, "years_to_detect": SH.years_to_detect(iv.estimate) if iv.estimate > 0 else None,
            "diff": diff, "ms": _ms(t0)}


# ---------------------------------------------------------------- Plate VI: risk parity, Black–Litterman, CVaR LP
def parity(end: int | None = None, lookback: int = 504):
    t0 = time.perf_counter()
    m = _market()
    end, W = _window(end, lookback)
    S = Cv.ledoit_wolf_corr(W).cov * ANNUAL
    n = len(S)
    w_rp, it = RP.erc(S)
    w_eq = np.full(n, 1 / n)
    w_iv = 1 / np.sqrt(np.diag(S))
    w_iv /= w_iv.sum()
    w_mv = qp.portfolio(S).x
    rows = {}
    for k, w in (("equal", w_eq), ("inverse_vol", w_iv), ("risk_parity", w_rp), ("min_var", w_mv)):
        rows[k] = {"w": w, "rc": F.risk_contributions(w, S), "vol": float(math.sqrt(w @ S @ w))}
    return {"window": [m.dates[end - lookback], m.dates[end - 1]], "rows": rows, "iterations": it, "ms": _ms(t0)}


def black_litterman(views: list | None = None, tau: float = 0.05, delta: float = 2.5, lookback: int = 504, end: int | None = None):
    """views: [{"long": ticker, "short": ticker or null, "q": annual return, "conf": c}]"""
    t0 = time.perf_counter()
    m = _market()
    end, W = _window(end, lookback)
    S = Cv.ledoit_wolf_corr(W).cov * ANNUAL
    n = len(S)
    wb = np.full(n, 1 / n)
    views = views or []
    P, q, conf = [], [], []
    for v in views:
        row = np.zeros(n)
        if v.get("long") in m.tickers:
            row[m.tickers.index(v["long"])] += 1
        if v.get("short") in m.tickers:
            row[m.tickers.index(v["short"])] -= 1
        if np.any(row):
            P.append(row)
            q.append(float(v.get("q", 0)))
            conf.append(float(v.get("conf", 1)))
    post = BL.posterior(S, wb, np.array(P) if P else None, q, conf, delta, tau)
    # long-only, fully invested version of the posterior optimum: max μᵀw − (δ/2) wᵀΣw
    # Long-only, fully invested version: max μᵀw − (δ/2)wᵀΣw with the sample-based Σ. Using Σ rather than
    # Σ_BL = (1 + τ)Σ + … keeps the no-view answer exactly equal to the benchmark under the budget constraint.
    lo = qp.portfolio(S, post.mu, None, risk_aversion=delta)
    lo_prior = qp.portfolio(S, post.pi, None, risk_aversion=delta)
    return {"pi": post.pi, "mu": post.mu, "w": post.weights, "w_prior": post.weights_prior, "w_long": lo.x,
            "w_long_prior": lo_prior.x, "views": len(P), "window": [m.dates[end - lookback], m.dates[end - 1]], "ms": _ms(t0)}


def cvar_lp(alpha: float = 0.95, lookback: int = 504, end: int | None = None):
    t0 = time.perf_counter()
    m = _market()
    end, _ = _window(end, lookback)
    scen = m.simple[end - lookback : end]
    res = CV.min_cvar(scen, alpha)
    t1 = time.perf_counter()
    S = Cv.sample(m.R[end - lookback : end]).cov
    w_mv = qp.portfolio(S * 1e4).x
    out = {}
    for k, w in (("min_cvar", res.w), ("min_var", w_mv), ("equal", np.full(scen.shape[1], 1 / scen.shape[1]))):
        p = scen @ w
        v, c = risk.historical(p, alpha)
        out[k] = {"w": w, "var": v, "cvar": c, "vol": float(p.std(ddof=1) * math.sqrt(ANNUAL)), "loss": np.round(np.sort(-p)[::-1][:60], 5)}
    A, b, c, lo = CV.standard_form(scen * 100, alpha)
    return {"alpha": alpha, "window": [m.dates[end - lookback], m.dates[end - 1]], "status": res.status,
            "iterations": res.iterations, "residual": res.residual, "lp_ms": round((t1 - t0) * 1000, 1),
            "size": list(A.shape), "rows": out, "ms": _ms(t0)}


def dispatch(fn: str, args_json: str):
    return json.dumps(_clean(globals()[fn](**json.loads(args_json or "{}"))), allow_nan=False)
