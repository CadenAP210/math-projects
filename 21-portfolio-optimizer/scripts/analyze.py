"""Every number in the README, and the precomputed data the web page shows.

    python3 scripts/analyze.py [--quick]

Writes results/metrics.json, results/*.png, data/web/metrics.json and data/web/backtest.json. SciPy and
project 15's interior-point solver are used here only as references the NumPy code is checked against.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linprog, minimize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "15-lp-solver"))

from lp import ipm  # noqa: E402

from folio import backtest as B  # noqa: E402
from folio import blacklitterman as BL  # noqa: E402
from folio import covariance as Cv  # noqa: E402
from folio import cvar as CV  # noqa: E402
from folio import data  # noqa: E402
from folio import frontier as F  # noqa: E402
from folio import qp  # noqa: E402
from folio import risk  # noqa: E402
from folio import riskparity as RP  # noqa: E402
from folio import sharpe as SH  # noqa: E402
from folio import stats as ST  # noqa: E402

QUICK = "--quick" in sys.argv
RES = ROOT / "results"
WEB = ROOT / "data/web"
RES.mkdir(exist_ok=True)
WEB.mkdir(parents=True, exist_ok=True)
BOOT = 500 if QUICK else 2000

NON_EQUITY = ("TLT", "IEF", "SHY", "LQD", "HYG", "GLD", "SLV", "USO")
log_lines: list[str] = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


def rnd(x, d=6):
    if isinstance(x, dict):
        return {k: rnd(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, d) for v in x]
    if isinstance(x, np.ndarray):
        return rnd(x.tolist(), d)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        if not math.isfinite(x):
            return None
        return float(f"{x:.{d}g}")
    if isinstance(x, np.integer):
        return int(x)
    return x


m = data.load()
T, n = m.R.shape
S_simple = m.simple
idx = {t: i for i, t in enumerate(m.tickers)}
metrics: dict = {
    "data": {
        "first": m.dates[0], "last": m.dates[-1], "days": T, "assets": n, "tickers": m.tickers,
        "names": m.names, "rf_last": float(m.rf[-1] * 252), "rf_mean": float(m.rf.mean() * 252),
    }
}
say(f"{n} assets, {T} daily returns, {m.dates[0]} .. {m.dates[-1]}")

# ---------------------------------------------------------------- 1. fat tails
t0 = time.perf_counter()
norm_rows = []
for t in m.tickers:
    x = m.R[:, idx[t]]
    mo = ST.moments(x)
    f = ST.fit_t(x)
    tc = ST.tail_counts(x, (3, 4, 5))
    norm_rows.append({
        "ticker": t, "sd": mo.sd * math.sqrt(252), "skew": mo.skew, "exkurt": mo.exkurt, "jb": mo.jb, "jb_p": mo.jb_p,
        "nu": f.nu, "dll": f.loglik - ST.normal_loglik(x),
        "beyond3": tc[0]["seen"], "beyond4": tc[1]["seen"], "beyond5": tc[2]["seen"],
    })
exp_tails = {k["k"]: k["expected"] for k in ST.tail_counts(m.R[:, 0], (3, 4, 5))}
spy_worst = int(np.argmin(m.R[:, idx["SPY"]]))
z_worst = (m.R[spy_worst, idx["SPY"]] - m.R[:, idx["SPY"]].mean()) / m.R[:, idx["SPY"]].std(ddof=1)
metrics["normality"] = {
    "rows": norm_rows, "expected_beyond": exp_tails,
    "all_reject": all(r["jb_p"] < 1e-10 for r in norm_rows),
    "nu_median": float(np.median([r["nu"] for r in norm_rows])),
    "spy_worst_day": m.dates[spy_worst], "spy_worst_return": float(np.expm1(m.R[spy_worst, idx["SPY"]])),
    "spy_worst_sigma": float(z_worst),
    "spy_worst_normal_one_in_years": float(1 / (0.5 * math.erfc(-z_worst / math.sqrt(2))) / 252),
}
spy = next(r for r in norm_rows if r["ticker"] == "SPY")
say(f"normality: every JB p < 1e-10: {metrics['normality']['all_reject']}; SPY exkurt {spy['exkurt']:.1f}, "
    f"beyond 4σ {spy['beyond4']} (normal expects {exp_tails[4]:.2f}), t ν {spy['nu']:.2f}; median ν {metrics['normality']['nu_median']:.2f}")
say(f"  SPY worst day {m.dates[spy_worst]} {np.expm1(m.R[spy_worst, idx['SPY']]):.2%} = {z_worst:.1f}σ "
    f"(normal: once in {metrics['normality']['spy_worst_normal_one_in_years']:.3g} years)  [{time.perf_counter() - t0:.1f}s]")

# ---------------------------------------------------------------- 2. frontier: closed form vs QP solvers
W2 = m.R[-504:]
mu2 = W2.mean(0) * 252
S2 = Cv.sample(W2).cov * 252
fr = F.frontier(S2, mu2)
targets = np.linspace(fr.gmv_return, float(mu2.max()) * 0.95, 20)
cmp = {"own_qp": [], "ipm": [], "slsqp": [], "slsqp_fail": 0}
lo_cmp = {"ipm": [], "slsqp": [], "obj_ipm": [], "obj_slsqp": [], "own_ms": [], "ipm_ms": []}
for r in targets:
    w = fr.weights(r)
    q = qp.portfolio(S2, mu2, r, lb=-np.inf)
    cmp["own_qp"].append(float(np.abs(q.x - w).max()))
    A = np.vstack([np.ones(n), mu2])
    # long–short via IPM: w = p − q with p, q ≥ 0
    Q = np.block([[2 * S2, -2 * S2], [-2 * S2, 2 * S2]])
    ri = ipm.solve(np.hstack([A, -A]), np.array([1.0, r]), np.zeros(2 * n), Q=Q)
    cmp["ipm"].append(float(np.abs(ri.x[:n] - ri.x[n:] - w).max()))
    ref = minimize(lambda v: v @ S2 @ v, np.ones(n) / n, jac=lambda v: 2 * S2 @ v, method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}, {"type": "eq", "fun": lambda v, r=r: mu2 @ v - r}],
                   options={"ftol": 1e-15, "maxiter": 1000})
    cmp["slsqp"].append(float(np.abs(ref.x - w).max()))
    cmp["slsqp_fail"] += int(not ref.success)
lo_targets = np.linspace(0, float(mu2.max()) * 0.999, 20)
lo_front = []
for r in lo_targets:
    t1 = time.perf_counter()
    q = qp.portfolio(S2, mu2, float(r))
    t2 = time.perf_counter()
    A = np.vstack([np.r_[np.ones(n), 0], np.r_[mu2, -1]])
    Qz = np.zeros((n + 1, n + 1))
    Qz[:n, :n] = 2 * S2
    ri = ipm.solve(A, np.array([1.0, r]), np.zeros(n + 1), Q=Qz)
    t3 = time.perf_counter()
    ref = minimize(lambda v: v @ S2 @ v, np.ones(n) / n, jac=lambda v: 2 * S2 @ v, method="SLSQP", bounds=[(0, None)] * n,
                   constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}, {"type": "ineq", "fun": lambda v, r=r: mu2 @ v - r}],
                   options={"ftol": 1e-15, "maxiter": 1000})
    lo_cmp["ipm"].append(float(np.abs(ri.x[:n] - q.x).max()))
    lo_cmp["slsqp"].append(float(np.abs(ref.x - q.x).max()))
    lo_cmp["obj_ipm"].append(float((ri.objective - q.objective) / q.objective))
    lo_cmp["obj_slsqp"].append(float((ref.fun - q.objective) / q.objective))
    lo_cmp["own_ms"].append((t2 - t1) * 1e3)
    lo_cmp["ipm_ms"].append((t3 - t2) * 1e3)
    lo_front.append([float(np.sqrt(q.objective)), float(mu2 @ q.x), int((q.x > 1e-8).sum())])
ls_front = [[float(np.sqrt(fr.variance(r))), float(r)] for r in np.linspace(fr.gmv_return - 0.3, float(mu2.max()) * 1.3, 40)]
metrics["frontier"] = {
    "window": [m.dates[-504], m.dates[-1]],
    "closed_vs_own_qp": max(cmp["own_qp"]), "closed_vs_ipm": max(cmp["ipm"]), "closed_vs_slsqp": max(cmp["slsqp"]),
    "slsqp_fail": cmp["slsqp_fail"],
    "longonly_own_vs_ipm": max(lo_cmp["ipm"]), "longonly_own_vs_slsqp": max(lo_cmp["slsqp"]),
    "longonly_obj_ipm_minus_own": max(lo_cmp["obj_ipm"]), "longonly_obj_slsqp_minus_own_min": min(lo_cmp["obj_slsqp"]),
    "longonly_obj_slsqp_minus_own_max": max(lo_cmp["obj_slsqp"]),
    "own_ms_median": float(np.median(lo_cmp["own_ms"])), "ipm_ms_median": float(np.median(lo_cmp["ipm_ms"])),
    "gmv_vol": float(math.sqrt(1 / fr.A)), "gmv_return": fr.gmv_return,
    "insample_max_sharpe": fr.max_sharpe(float(m.rf[-504:].mean() * 252)),
    "longshort": ls_front, "longonly": lo_front,
    "A": fr.A, "B": fr.B, "C": fr.C, "D": fr.D,
}
say(f"frontier ({m.dates[-504]}..): closed form vs own QP {max(cmp['own_qp']):.1e}, vs IPM {max(cmp['ipm']):.1e}, "
    f"vs SLSQP {max(cmp['slsqp']):.1e} ({cmp['slsqp_fail']} SLSQP failures)")
say(f"  long-only: own vs IPM {max(lo_cmp['ipm']):.1e}, vs SLSQP {max(lo_cmp['slsqp']):.1e}; objective SLSQP−own in "
    f"[{min(lo_cmp['obj_slsqp']):.1e}, {max(lo_cmp['obj_slsqp']):.1e}]; own {np.median(lo_cmp['own_ms']):.1f} ms, IPM {np.median(lo_cmp['ipm_ms']):.1f} ms")
say(f"  in-sample max Sharpe {metrics['frontier']['insample_max_sharpe']:.2f} (the estimation-error warning)")

# ---------------------------------------------------------------- 3. covariance: out-of-sample variance
t0 = time.perf_counter()
eq_cols = [idx[t] for t in m.tickers if t not in NON_EQUITY]
ests = ("sample", "ledoit_wolf", "ledoit_wolf_corr", "ledoit_wolf_cc")
sweep = {}
for label, R in (("all", m.R), ("equity", m.R[:, eq_cols])):
    reb, out, sh = B.oos_variance_sweep(R, m.dates, estimators=ests)
    rows = []
    for L in out["sample"]:
        base = np.log(np.array(out["sample"][L]))
        row = {"lookback": L}
        for e in ests:
            v = np.array(out[e][L])
            d = np.log(v) - base
            row[e] = {"vol": float(np.sqrt(v.mean())), "shrinkage": float(np.mean(sh[e][L])),
                      "logratio": float(d.mean()), "t": float(d.mean() / d.std(ddof=1) * math.sqrt(len(d))) if e != "sample" else 0.0,
                      "wins": float((d < 0).mean()) if e != "sample" else 0.0}
        rows.append(row)
    sweep[label] = {"months": len(reb), "first": m.dates[reb[0]], "assets": R.shape[1], "rows": rows}
    say(f"OOS min-variance vol, {label} ({R.shape[1]} assets, {len(reb)} months from {m.dates[reb[0]]}):")
    for row in rows:
        say("   L={:5d} ".format(row["lookback"]) + "  ".join(f"{e} {row[e]['vol']:.2%}" + (f" (t {row[e]['t']:+.1f})" if e != "sample" else "") for e in ests))
# eigenvalues of the correlation matrix vs Marchenko–Pastur
Cw = Cv.correlation(Cv.sample(W2).cov)
ev = np.sort(np.linalg.eigvalsh(Cw))[::-1]
rng = np.random.default_rng(0)
shuffled = np.column_stack([rng.permutation(W2[:, j]) for j in range(n)])
ev_shuf = np.sort(np.linalg.eigvalsh(Cv.correlation(Cv.sample(shuffled).cov)))[::-1]
q = n / 504
mp_lo, mp_hi = Cv.mp_edges(q)
# shrinkage intensity over time (504-day windows, monthly)
reb_all = B.month_starts(m.dates)
reb_all = reb_all[reb_all >= 504]
shrink_t = {e: [] for e in ("ledoit_wolf", "ledoit_wolf_corr", "ledoit_wolf_cc")}
for t in reb_all:
    for e in shrink_t:
        shrink_t[e].append(Cv.ESTIMATORS[e](m.R[t - 504 : t]).shrinkage)
metrics["covariance"] = {
    "sweep": sweep, "eigen": ev.tolist(), "eigen_shuffled": ev_shuf.tolist(), "mp": [mp_lo, mp_hi], "q": q,
    "eigen_top_share": float(ev[0] / n), "eigen_above_mp": int((ev > mp_hi).sum()),
    "shrink_dates": [m.dates[t] for t in reb_all], "shrink": shrink_t,
    "var_ratio": float(np.diag(S2).max() / np.diag(S2).min()),
}
say(f"  correlation eigenvalues: top {ev[0]:.1f} ({ev[0] / n:.0%} of the trace), {int((ev > mp_hi).sum())} above the MP edge {mp_hi:.2f}; "
    f"shuffled data top {ev_shuf[0]:.2f}; variance ratio max/min {metrics['covariance']['var_ratio']:.0f}  [{time.perf_counter() - t0:.1f}s]")

# ---------------------------------------------------------------- 4. VaR backtests
t0 = time.perf_counter()
w_eq = np.full(n, 1 / n)
w_6040 = np.zeros(n)
w_6040[idx["SPY"]], w_6040[idx["IEF"]] = 0.6, 0.4
ports = {"SPY": S_simple[:, idx["SPY"]], "60/40": S_simple @ w_6040, "1/N": S_simple @ w_eq}
var_rows = []
var_series = {}
for pname, r in ports.items():
    for alpha in (0.95, 0.99):
        for meth in risk.METHODS:
            s, v, c = risk.rolling_var(r, alpha, 500, meth)
            bt = risk.backtest(r[s:], v, alpha)
            hits = -r[s:] > v
            es_ratio = float((-r[s:][hits]).mean() / c[hits].mean()) if hits.any() else None
            var_rows.append({"portfolio": pname, "alpha": alpha, "method": meth, "T": bt.T, "expected": bt.expected,
                             "exceed": bt.exceedances, "kupiec_p": bt.kupiec_p, "ind_p": bt.christoffersen_p,
                             "cc_p": bt.cc_p, "n11": bt.n11, "zones": bt.zones, "es_ratio": es_ratio})
            if pname == "SPY" and alpha == 0.99:
                var_series[meth] = v
say("VaR backtests, 500-day window (exceedances / expected, Kupiec p, independence p):")
for row in var_rows:
    if row["alpha"] == 0.99:
        say(f"   {row['portfolio']:5s} {row['method']:10s} {row['exceed']:4d}/{row['expected']:.0f}  pof {row['kupiec_p']:.2g}  ind {row['ind_p']:.2g}  red {row['zones'].get('red', '-')}  realised/CVaR {row['es_ratio'] and round(row['es_ratio'], 2)}")
# one-day comparison of all methods on the last day, 1/N
last = slice(T - 500, T)
r_last = ports["1/N"][last]
one_day = {
    "historical": risk.historical(r_last, 0.99), "normal": risk.normal(r_last, 0.99), "student_t": risk.student_t(r_last, 0.99),
    "mc_normal": risk.monte_carlo(m.R[last], w_eq, 0.99, 100_000, "normal"),
    "mc_t": risk.monte_carlo(m.R[last], w_eq, 0.99, 100_000, "t", nu=4.0),
    "cornish_fisher": (risk.cornish_fisher(r_last, 0.99), None),
}
metrics["var"] = {"window": 500, "start": m.dates[500], "rows": var_rows, "one_day": one_day}
say("  last-day 99% VaR / CVaR of 1/N: " + ", ".join(f"{k} {v[0]:.2%}" + (f"/{v[1]:.2%}" if v[1] else "") for k, v in one_day.items())
    + f"  [{time.perf_counter() - t0:.1f}s]")

# ---------------------------------------------------------------- 5. walk-forward backtest
t0 = time.perf_counter()
strats = B.strategies(m.tickers)
results = {}
timing = {}
for name, f in strats.items():
    t1 = time.perf_counter()
    results[name] = B.run(m.R, m.rf, m.dates, f, name, lookback=504, cost_bps=10)
    timing[name] = time.perf_counter() - t1
summ = {name: r.summary(n_boot=BOOT) for name, r in results.items()}
ref_name = "1/N"
for name, r in results.items():
    if name == ref_name:
        continue
    iv, p = SH.bootstrap_difference(r.excess, results[ref_name].excess, n_boot=BOOT)
    summ[name]["vs_1n"] = {"diff": iv.estimate, "low": iv.low, "high": iv.high, "p": p}
say(f"walk-forward from {m.dates[results['1/N'].start]} ({len(results['1/N'].returns)} days, monthly, 504-day lookback, 10 bp):")
for name, s in summ.items():
    d = s.get("vs_1n")
    say(f"   {name:28s} CAGR {s['cagr']:6.2%} vol {s['vol']:6.2%} SR {s['sharpe']:5.2f} [{s['sharpe_lo']:5.2f},{s['sharpe_hi']:5.2f}] "
        f"MDD {s['max_drawdown']:5.1%} turn {s['turnover']:5.2f}/yr" + (f"  ΔSR vs 1/N {d['diff']:+.2f} [{d['low']:+.2f},{d['high']:+.2f}]" if d else "")
        + f"  ({timing[name]:.1f}s)")
# cost sensitivity
cost_rows = []
for name in ("1/N", "Min-var long-only, LW", "Risk parity", "Max Sharpe long-only", "Min-var, sample"):
    row = {"name": name}
    for c in (0, 10, 25, 50, 100):
        rr = B.run(m.R, m.rf, m.dates, strats[name], name, 504, c)
        row[str(c)] = SH.sharpe(rr.excess)
    cost_rows.append(row)
say("  Sharpe by cost (bp): " + "; ".join(f"{r['name']}: " + " ".join(f"{r[k]:.2f}" for k in ("0", "10", "25", "50", "100")) for r in cost_rows))
# lookahead demonstration: the same max-Sharpe rule, but each window ends 21 trading days in the future
R_shift = np.vstack([m.R[21:], np.zeros((21, n))])  # each window ends 21 days in the future
cheat = B.run(R_shift, m.rf, m.dates, strats["Max Sharpe long-only"], "with lookahead", 504, 10)
# returns must be earned on the true series: rerun by hand with weights chosen on shifted windows
w_cheat = cheat.weights


def replay(past, ctx, it=iter(range(len(w_cheat)))):
    return w_cheat[next(it)]


cheat_real = B.run(m.R, m.rf, m.dates, replay, "Max Sharpe with 21 days of lookahead", 504, 10)
summ["lookahead"] = cheat_real.summary(n_boot=BOOT)
say(f"  lookahead bug (window shifted 21 days into the future): Sharpe {summ['lookahead']['sharpe']:.2f}, CAGR {summ['lookahead']['cagr']:.1%}")
# the same minimum-variance rules on the 23 equity funds and stocks alone, where no near-cash fund is available
eq_names = [m.tickers[i] for i in eq_cols]
eq_summ = {}
for name, f in B.equity_strategies().items():
    rr = B.run(m.R[:, eq_cols], m.rf, m.dates, f, name, 504, 10)
    eq_summ[name] = rr.summary(n_boot=BOOT)
say("  equities only (" + str(len(eq_cols)) + "): " + "; ".join(f"{k} vol {v['vol']:.1%} SR {v['sharpe']:.2f}" for k, v in eq_summ.items()))
# audit every monthly min-CVaR solve against HiGHS
audit = {"n": 0, "optimal": 0, "max_rel_cvar": 0.0, "max_dw": 0.0, "max_resid": 0.0}
for t in results["Min-CVaR 95%"].rebalance_at[:: (6 if QUICK else 1)]:
    scen = S_simple[t - 504 : t]
    res = CV.min_cvar(scen, 0.95)
    A, b, c, lo = CV.standard_form(scen * 100, 0.95)
    h = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    hv = (h.fun + lo) / 100
    audit["n"] += 1
    audit["optimal"] += res.status == "optimal"
    audit["max_rel_cvar"] = max(audit["max_rel_cvar"], abs(res.cvar - hv) / hv)
    audit["max_dw"] = max(audit["max_dw"], float(np.abs(res.w - h.x[:n]).max()))
    audit["max_resid"] = max(audit["max_resid"], res.residual)
say(f"  min-CVaR audit: {audit['optimal']}/{audit['n']} solves reported optimal; worst CVaR vs HiGHS {audit['max_rel_cvar']:.1e} relative, "
    f"worst |Δw| {audit['max_dw']:.1e}, worst residual {audit['max_resid']:.1e}")
metrics["backtest"] = {"equity": {"assets": eq_names, "summary": eq_summ}, "cvar_audit": audit, "start": m.dates[results["1/N"].start], "days": len(results["1/N"].returns), "lookback": 504,
                       "cost_bps": 10, "summary": summ, "costs": cost_rows, "seconds": timing}
say(f"  [{time.perf_counter() - t0:.1f}s]")

# ---------------------------------------------------------------- 6. Sharpe ratio uncertainty
t0 = time.perf_counter()
x_spy = results["SPY"].excess
sr = SH.sharpe(x_spy)
blocks = {}
for b in (1, 5, 21, 63, 126):
    iv, _ = SH.bootstrap(x_spy, BOOT, float(b))
    blocks[b] = [iv.low, iv.high, iv.se]
cov_sim = {"lo": 0, "mertens": 0, "boot": 0}
rng = np.random.default_rng(42)
n_sim = 100 if QUICK else 300
Tsim, true_sr = 2520, 0.5
for _ in range(n_sim):
    # GARCH(1,1) with t(5) shocks: fat tails and volatility clustering, like the data
    e = rng.standard_t(5, Tsim) / math.sqrt(5 / 3)
    h = np.empty(Tsim)
    h[0] = 1e-4
    xs = np.empty(Tsim)
    for t in range(Tsim):
        if t:
            h[t] = 1e-6 + 0.09 * xs[t - 1] ** 2 + 0.9 * h[t - 1]
        xs[t] = math.sqrt(h[t]) * e[t]
    xs += true_sr / math.sqrt(252) * math.sqrt(1e-6 / (1 - 0.99))
    s_hat = SH.sharpe(xs)
    cov_sim["lo"] += abs(s_hat - true_sr) < 1.96 * SH.se_lo(s_hat, Tsim)
    cov_sim["mertens"] += abs(s_hat - true_sr) < 1.96 * SH.se_mertens(xs)
    iv, _ = SH.bootstrap(xs, 400, 21.0, seed=int(rng.integers(1 << 30)))
    cov_sim["boot"] += iv.low < true_sr < iv.high
metrics["sharpe"] = {
    "spy": {"sharpe": sr, "se_lo": SH.se_lo(sr, len(x_spy)), "se_mertens": SH.se_mertens(x_spy), "blocks": blocks},
    "years_to_detect": {str(s): SH.years_to_detect(s) for s in (0.25, 0.5, 1.0)},
    "coverage": {k: v / n_sim for k, v in cov_sim.items()}, "coverage_sims": n_sim,
}
say(f"Sharpe SPY {sr:.2f}: Lo SE {SH.se_lo(sr, len(x_spy)):.3f}, Mertens {SH.se_mertens(x_spy):.3f}, bootstrap SE by block "
    + ", ".join(f"{b}:{v[2]:.3f}" for b, v in blocks.items()))
say(f"  coverage of 95% intervals on GARCH-t data ({n_sim} sims): " + ", ".join(f"{k} {v / n_sim:.1%}" for k, v in cov_sim.items())
    + f"; years to detect SR 0.5: {SH.years_to_detect(0.5):.1f}  [{time.perf_counter() - t0:.1f}s]")

# ---------------------------------------------------------------- 7. stretch: risk parity, Black–Litterman, CVaR LP
Slw = Cv.ledoit_wolf_corr(W2).cov
w_rp, it_rp = RP.erc(Slw)
rc_eq = F.risk_contributions(w_eq, Slw)
bl_views = {"P": [[("XLK", 1), ("XLU", -1)], [("GLD", 1)]], "q": [0.03, 0.06], "conf": [1.0, 0.5]}
P = np.zeros((2, n))
for k, row in enumerate(bl_views["P"]):
    for t, v in row:
        P[k, idx[t]] = v
post = BL.posterior(Slw * 252, w_eq, P, bl_views["q"], bl_views["conf"])
lp_rows = []
for W, al in ((252, 0.95), (504, 0.95), (504, 0.99), (1000, 0.95)):
    scen = S_simple[-W:]
    t1 = time.perf_counter()
    res = CV.min_cvar(scen, al)
    t2 = time.perf_counter()
    A, b, c, lo = CV.standard_form(scen * 100, al)
    h = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
    t3 = time.perf_counter()
    lp_rows.append({"window": W, "alpha": al, "status": res.status, "iterations": res.iterations, "cvar": res.cvar,
                    "highs": (h.fun + lo) / 100, "dw": float(np.abs(res.w - h.x[:n]).max()), "ms": (t2 - t1) * 1e3,
                    "highs_ms": (t3 - t2) * 1e3, "holdings": int((res.w > 1e-4).sum()), "vars": A.shape[1], "rows": A.shape[0]})
metrics["stretch"] = {
    "risk_parity": {"iterations": it_rp, "w": w_rp.tolist(), "rc_spread": float(np.ptp(F.risk_contributions(w_rp, Slw))),
                    "rc_equal_weight": rc_eq.tolist()},
    "black_litterman": {"views": bl_views, "pi": post.pi.tolist(), "mu": post.mu.tolist(), "w": post.weights.tolist()},
    "cvar_lp": lp_rows,
}
say(f"risk parity: {it_rp} Newton steps, contribution spread {np.ptp(F.risk_contributions(w_rp, Slw)):.1e}; equal weight's "
    f"largest contribution {rc_eq.max():.1%} ({m.tickers[int(np.argmax(rc_eq))]}), smallest {rc_eq.min():.2%}")
for r in lp_rows:
    say(f"  CVaR LP W={r['window']} α={r['alpha']}: {r['status']} in {r['iterations']} its {r['ms']:.0f} ms, CVaR {r['cvar']:.4%} vs HiGHS "
        f"{r['highs']:.4%}, |Δw| {r['dw']:.1e}, {r['holdings']} holdings")

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
ink, red, blue, gold = "#1d5a43", "#a3262a", "#2b4a6f", "#9a7b2f"
fig, ax = plt.subplots(figsize=(6.4, 4))
ls = np.array(ls_front)
lo_arr = np.array(lo_front)
ax.plot(ls[:, 0], ls[:, 1], color=ink, label="short sales allowed (closed form)")
ax.plot(lo_arr[:, 0], lo_arr[:, 1], color=red, label="long only (active-set QP)")
ax.scatter(np.sqrt(np.diag(S2)), mu2, s=10, color="#555")
for t in ("SPY", "TLT", "GLD", "SHY", "AAPL", "USO"):
    ax.annotate(t, (math.sqrt(S2[idx[t], idx[t]]), mu2[idx[t]]), fontsize=7, xytext=(3, 2), textcoords="offset points")
ax.set_xlabel("volatility (annual)")
ax.set_ylabel("mean return (annual, in-sample)")
ax.set_xlim(0, float(np.sqrt(np.diag(S2)).max()) * 1.05)
ax.legend(frameon=False)
ax.set_title(f"Frontier on {m.dates[-504]} .. {m.dates[-1]}")
fig.tight_layout()
fig.savefig(RES / "frontier.png", dpi=150)
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True)
labels = {"sample": "sample", "ledoit_wolf": "LW, identity", "ledoit_wolf_corr": "LW, correlation", "ledoit_wolf_cc": "LW, const. corr."}
cols = {"sample": "#333", "ledoit_wolf": gold, "ledoit_wolf_corr": blue, "ledoit_wolf_cc": red}
for ax, label in zip(axs, ("all", "equity")):
    rows = sweep[label]["rows"]
    Ls = [r["lookback"] for r in rows]
    for e in ests:
        ax.plot(Ls, [r[e]["vol"] for r in rows], "o-", ms=3, color=cols[e], label=labels[e])
    ax.set_xscale("log")
    ax.set_xticks(Ls, [str(L) for L in Ls])
    ax.set_title(f"{sweep[label]['assets']} assets ({label})")
    ax.set_xlabel("lookback (days)")
axs[0].set_ylabel("out-of-sample vol of min-var portfolio")
axs[1].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(RES / "oos_variance.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.2))
r = ports["SPY"][500:]
x = np.arange(len(r))
ax.plot(x, -r, color="#999", lw=0.4)
for meth, colr in (("normal", gold), ("filtered", blue)):
    ax.plot(x, var_series[meth], color=colr, lw=0.8, label=f"99% VaR, {meth}")
    h = -r > var_series[meth]
    ax.scatter(x[h], -r[h], s=6, color=colr)
ax.set_ylabel("daily loss of SPY")
ticks = np.arange(0, len(r), 504)
ax.set_xticks(ticks, [m.dates[500 + i][:4] for i in ticks])
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(RES / "var_backtest.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
for name, colr in (("SPY", "#999"), ("1/N", "#333"), ("Risk parity", ink), ("Min-var long-only, LW", blue), ("Max Sharpe long-only", red), ("Min-CVaR 95%", gold)):
    rr = results[name].returns
    ax.plot(np.cumprod(1 + rr), color=colr, lw=1, label=name)
ax.set_yscale("log")
ticks = np.arange(0, len(rr), 504)
ax.set_xticks(ticks, [m.dates[results["SPY"].start + i][:4] for i in ticks])
ax.set_ylabel("growth of $1 (log)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(RES / "backtest.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- web data
week = np.arange(0, len(results["1/N"].returns), 5)
bt_web = {"start": metrics["backtest"]["start"], "dates": [m.dates[results["1/N"].start + i] for i in week], "series": {}}
for name, r in results.items():
    wealth = np.cumprod(1 + r.returns)
    bt_web["series"][name] = {
        "wealth": rnd(wealth[week], 5),
        "rebalance": [m.dates[t] for t in r.rebalance_at],
        "weights": rnd(np.round(r.weights, 4), 4),
        "turnover": rnd(r.turnover, 4),
    }
(WEB / "backtest.json").write_text(json.dumps(bt_web, separators=(",", ":")))
web = rnd(metrics, 6)
(WEB / "metrics.json").write_text(json.dumps(web, separators=(",", ":")))
(RES / "metrics.json").write_text(json.dumps(web, indent=1))
(RES / "analyze.log").write_text("\n".join(log_lines) + "\n")
say(f"wrote {WEB / 'metrics.json'} ({(WEB / 'metrics.json').stat().st_size // 1024} KB), backtest.json "
    f"({(WEB / 'backtest.json').stat().st_size // 1024} KB)")
