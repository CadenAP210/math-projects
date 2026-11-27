"""Every number in the README comes from this script. Writes results/analyze.log, results/metrics.json, the PNG
figures, and the files the web page reads (data/web/*.json).

Run scripts/walkforward.py first (it writes results/walkforward.npz and results/learning.npz).

    python3 scripts/analyze.py
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fcast import acf as A  # noqa: E402
from fcast import ar as AR  # noqa: E402
from fcast import arima as M  # noqa: E402
from fcast import data  # noqa: E402
from fcast import evaluate as EV  # noqa: E402
from fcast import holtwinters as HW  # noqa: E402
from fcast import metrics as MT  # noqa: E402
from fcast import models as MD  # noqa: E402

RES = ROOT / "results"
WEB = ROOT / "data" / "web"
LOG: list[str] = []


def say(*parts):
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


def r(x, d=4):
    if isinstance(x, dict):
        return {k: r(v, d) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [r(v, d) for v in x]
    if isinstance(x, np.ndarray):
        return r(x.tolist(), d)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), d)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    t_start = time.perf_counter()
    RES.mkdir(exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    s = data.load()
    out: dict = {}
    test_first = np.nonzero(s.date >= dt.date(2025, 11, 26).toordinal())[0][0]
    train = slice(0, test_first)
    say("== Data")
    say(f"{len(s)} hours, {s.utc[0]} to {s.utc[-1]} UTC")
    miss = int(np.sum(~np.isfinite(s.raw)))
    glitch = len(s.repaired) - miss
    say(f"missing hours {miss}, glitches repaired {glitch}, FPL day-ahead forecast missing {int(np.sum(~np.isfinite(s.fpl)))}")
    say(f"demand mean {s.demand.mean():.0f} MWh, min {s.demand.min():.0f}, max {s.demand.max():.0f}")
    pk = int(np.argmax(s.demand))
    say(f"peak hour {s.utc[pk]} UTC, {s.demand[pk]:.0f} MWh, temperature {s.temp[pk]:.1f} C")
    fe = s.temp_fc - s.temp
    say(f"day-earlier temperature forecast: RMSE {np.sqrt(np.mean(fe**2)):.2f} C, bias {fe.mean():+.2f} C")
    corr = np.corrcoef(s.temp, s.demand)[0, 1]
    say(f"correlation of hourly temperature and demand {corr:.3f}")
    out["data"] = {"hours": len(s), "first": s.utc[0], "last": s.utc[-1], "missing": miss, "glitches": glitch,
                   "mean": s.demand.mean(), "peak": s.demand[pk], "peak_utc": s.utc[pk], "peak_temp": s.temp[pk],
                   "temp_fc_rmse": float(np.sqrt(np.mean(fe**2))), "temp_fc_bias": float(fe.mean()),
                   "test_first_utc": s.utc[test_first]}

    # ------------------------------------------------------------ 1. stationarity
    say("\n== 1. Autocorrelation and differencing (log demand, training years)")
    ly = np.log(s.demand[train])
    variants = {"log demand": ly, "differenced at 24 h": A.difference(ly, 24),
                "differenced at 24 h, then 1 h": A.difference(A.difference(ly, 24), 1)}
    stat = {}
    for name, x in variants.items():
        ad, kp = A.adf(x), A.kpss(x)
        rr = A.acf(x, 24 * 14)
        say(f"{name:32s} ADF {ad['stat']:8.2f} (5% crit {ad['crit'][0.05]:.2f})   KPSS {kp['stat']:7.3f} (5% crit 0.463)"
            f"   ACF lag 1 {rr[1]:.3f}, lag 24 {rr[24]:.3f}, lag 168 {rr[168]:.3f}")
        stat[name] = {"adf": ad["stat"], "adf_crit": ad["crit"][0.05], "kpss": kp["stat"], "acf1": rr[1],
                      "acf24": rr[24], "acf168": rr[168]}
    out["stationarity"] = stat

    # ------------------------------------------------------------ 2. Yule-Walker vs least squares
    say("\n== 2. AR(p) by Yule–Walker and by least squares, on log demand differenced at 24 h")
    x = variants["differenced at 24 h"]
    p_best, aic = AR.choose_order(x, 72)
    yw, ls = AR.yule_walker(x, p_best), AR.least_squares(x, p_best)
    diff = np.abs(yw.phi - ls.phi)
    say(f"AIC picks p = {p_best} of 0..72; largest coefficient gap {diff.max():.2e}, typical {np.median(diff):.2e}")
    say(f"innovation sd: Yule–Walker {np.sqrt(yw.sigma2):.5f}, least squares {np.sqrt(ls.sigma2):.5f}")
    say(f"largest coefficients (lag: YW / LS): " + ", ".join(
        f"{k + 1}: {yw.phi[k]:+.3f}/{ls.phi[k]:+.3f}" for k in np.argsort(-np.abs(yw.phi))[:5]))
    say(f"stationary: Yule–Walker {AR.is_stationary(yw.phi)}, least squares {AR.is_stationary(ls.phi)}")
    out["ar"] = {"p": p_best, "max_gap": diff.max(), "median_gap": float(np.median(diff)), "sd_yw": np.sqrt(yw.sigma2),
                 "sd_ls": np.sqrt(ls.sigma2), "phi_yw": yw.phi, "phi_ls": ls.phi, "aic": aic - aic.min()}

    # ------------------------------------------------------------ 3. Holt-Winters
    say("\n== 3. Holt–Winters on the 8 weeks before the test year")
    win = s.demand[test_first - 1344 - 15 : test_first - 15]
    hw = {}
    for name, m, seas in (("additive, daily", 24, "add"), ("additive, weekly", 168, "add"),
                          ("multiplicative, weekly", 168, "mul")):
        t0 = time.perf_counter()
        f = HW.fit(win, m, seas)
        secs = time.perf_counter() - t0
        rmse = np.sqrt(np.mean(f.resid[m:] ** 2))
        p = f.params()
        say(f"{name:24s} α {p['alpha']:.3f}  β* {p['beta_star']:.3f}  γ {p['gamma']:.3f}  φ {p['phi']:.3f}"
            f"  one-step RMSE {rmse:.0f} MWh  ({f.nfev} evaluations, {secs:.2f} s)")
        hw[name] = {**p, "rmse": rmse, "nfev": f.nfev}
    fadd = HW.fit(win, 168, "add")
    sim = HW.simulate(fadd, 39, 20000, np.random.default_rng(0)).std(axis=0)
    ana = np.sqrt(HW.variance_additive(fadd, 39))
    say(f"additive interval check: simulated vs closed-form sd at 39 h, {sim[-1]:.0f} vs {ana[-1]:.0f} MWh")
    out["hw"] = hw

    # ------------------------------------------------------------ 4. ARIMA by Kalman likelihood
    say("\n== 4. Seasonal ARIMA by Kalman-filter likelihood, 4 weeks of log demand")
    w4 = np.log(s.demand[test_first - 672 - 15 : test_first - 15])
    grid = []
    t0 = time.perf_counter()
    for p in range(0, 4):
        for q in range(0, 3):
            for Q in (0, 1):
                o = M.Order(p, 0, q, 0, 1, Q, 24)
                f = M.fit(w4, o)
                grid.append((f.aic, o, f))
    grid.sort(key=lambda g: g[0])
    say(f"{len(grid)} orders fitted in {time.perf_counter() - t0:.1f} s; best by AIC:")
    for aicv, o, f in grid[:5]:
        say(f"  {o.label():28s} AIC {aicv:9.1f}  log-lik {f.loglik:9.2f}")
    best = grid[0][2]
    lb = A.ljung_box(best.innovations(), 48, dof=best.order.nparams)
    say(f"Ljung–Box on its innovations, 48 lags: Q = {lb[0]:.1f}, p = {lb[1]:.3f}")
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        o = best.order
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = SARIMAX(w4, order=(o.p, 0, o.q), seasonal_order=(o.P, o.D, o.Q, o.s), trend="n",
                          simple_differencing=True).fit(disp=0)
        # statsmodels' parameter vector: AR, MA, seasonal MA, σ²
        mine = np.r_[best.phi[: o.p], best.theta[: o.q], [best.theta[o.s * k - 1] for k in range(1, o.Q + 1)], best.sigma2]
        at_mine = float(ref.model.loglike(mine))
        again = float(ref.model.fit(start_params=mine, disp=0).llf)
        say(f"statsmodels on the same model: its own optimum {ref.llf:.2f}; its likelihood at my estimates {at_mine:.6f}"
            f" (mine {best.loglik:.6f}); started from my estimates it ends at {again:.2f}")
        ref_ll = float(ref.llf)
    except ImportError:
        ref_ll = at_mine = None
    out["arima"] = {"best": best.order.label(), "loglik": best.loglik, "ref_loglik": ref_ll, "ref_at_mine": at_mine, "lb_q": lb[0], "lb_p": lb[1],
                    "table": [{"order": o.label(), "aic": a, "loglik": f.loglik} for a, o, f in grid[:8]]}

    # ------------------------------------------------------------ 5. walk-forward
    walk(s, out, test_first)

    (RES / "metrics.json").write_text(json.dumps(r(out), indent=1))
    page = {k: out[k] for k in ("data", "stationarity", "ar", "hw", "arima", "walk", "learning") if k in out}
    page["ar"] = {k: v for k, v in page["ar"].items() if k not in ("phi_yw", "phi_ls", "aic")}
    (WEB / "metrics.json").write_text(json.dumps(r(page), separators=(",", ":")))
    say(f"\nfinished in {time.perf_counter() - t_start:.0f} s")
    (RES / "analyze.log").write_text("\n".join(LOG) + "\n")


NAMES = {
    "snaive24": ("Same hour, latest day seen", "Same hour yesterday"),
    "snaive168": ("Same hour last week", "Same hour last week"),
    "hw_add24": ("Holt–Winters, additive, daily season", "HW additive daily"),
    "hw_add168": ("Holt–Winters, additive, weekly season", "HW additive weekly"),
    "hw_mul168": ("Holt–Winters, multiplicative, weekly season", "HW multiplicative"),
    "hw_add168_da": ("Holt–Winters additive, fitted to day-ahead error", "HW additive, day-ahead fit"),
    "hw_mul168_da": ("Holt–Winters multiplicative, fitted to day-ahead error", "HW mult., day-ahead fit"),
    "sarima": ("Seasonal ARIMA(2,0,1)(0,1,1)[24], Kalman likelihood", "Seasonal ARIMA"),
    "dhr": ("Harmonic regression + temperature, ARMA errors", "Harmonic regression"),
    "gbm": ("Gradient-boosted trees + temperature", "Boosted trees"),
    "fpl": ("FPL's own published day-ahead forecast", "FPL's forecast"),
}
CALIBRATED = ["snaive24", "hw_mul168_da", "sarima", "dhr", "gbm", "fpl"]
for _k in CALIBRATED:
    NAMES[_k + "_cal"] = (NAMES[_k][0] + ", ranges from its last 8 weeks", NAMES[_k][1] + ", calibrated")
GROUPS = [
    ("Rules of thumb", ["snaive24", "snaive168"]),
    ("Holt–Winters, textbook fit (next-hour error)", ["hw_add24", "hw_add168", "hw_mul168"]),
    ("Holt–Winters, fitted to the day-ahead error", ["hw_add168_da", "hw_mul168_da"]),
    ("State space", ["sarima"]),
    ("With the temperature forecast (stretch goals)", ["dhr", "gbm"]),
    ("Benchmark", ["fpl"]),
    ("Same forecasts, ranges set from each model's own misses over the previous 8 weeks", [k + "_cal" for k in CALIBRATED]),
]
ORDER = [k for _, ks in GROUPS for k in ks]


def walk(s, out, test_first):
    path = RES / "walkforward.npz"
    if not path.exists():
        say("\n(no results/walkforward.npz yet; run scripts/walkforward.py)")
        return
    say("\n== 5. Walk-forward test, issue 09:00 local, forecast the next day (16 to 39 hours ahead)")
    runs = EV.load(path)
    scale = MT.mase_scale(s.demand[:test_first], 24)
    say(f"MASE scale: in-sample mean absolute change over 24 h, {scale:.0f} MWh")
    ref = runs["snaive24"]
    days = len(np.unique(ref["T"]))
    say(f"{days} issue days, {len(ref['target'])} forecast hours per model")
    for k, run in list(runs.items()):
        assert np.array_equal(run["target"], ref["target"]), k
    for k in CALIBRATED:
        runs[k + "_cal"] = EV.recalibrate(runs[k], s.demand)
    table = {}
    say(f"{'model':54s} {'MASE':>6s} {'MAPE':>6s} {'80% caught (95% CI)':>22s} {'95% caught':>10s} {'IS80':>6s} {'secs':>6s}")
    for key in ORDER:
        run = runs.get(key)
        if run is None:
            continue
        sc = EV.score(run, s.demand, scale)
        table[key] = {"name": NAMES[key][0], "seconds": float(run["seconds"]), **sc}
        c80 = "–" if sc["cov80"] is None else f"{sc['cov80']:.3f} ({sc['cov80_lo']:.3f}–{sc['cov80_hi']:.3f})"
        c95 = "–" if sc["cov95"] is None else f"{sc['cov95']:.3f}"
        is80 = "–" if sc["is80"] is None else f"{sc['is80']:.2f}"
        say(f"{NAMES[key][0]:54s} {sc['mase']:6.3f} {sc['mape'] * 100:5.2f}% {c80:>22s} {c95:>10s} {is80:>6s} {float(run['seconds']):6.0f}")
    for key in ORDER:
        sc = table.get(key)
        if sc and sc["cov80"] is not None:
            say(f"  {NAMES[key][1]:28s} below the 80% range {sc['below80']:.3f}, above {sc['above80']:.3f}; "
                f"80% width {sc['width80']:.0f} MWh, 95% width {sc['width95']:.0f} MWh")

    tg = ref["target"]
    actual = s.demand[tg]
    hours = s.hour[tg]
    month = np.array([dt.date.fromordinal(int(d)).month for d in s.date[tg]])
    by_hour, by_month = {}, {}
    for key in ORDER:
        if key not in runs:
            continue
        e = np.abs(runs[key]["mean"] - actual)
        ok = np.isfinite(e)
        by_hour[key] = [float(np.mean(e[ok & (hours == h)]) / scale) for h in range(24)]
        by_month[key] = [float(np.mean(e[ok & (month == mth)]) / scale) for mth in range(1, 13)]
    say("\nMASE by month (Jan..Dec):")
    for key in ("snaive24", "hw_mul168_da", "sarima", "dhr", "gbm", "fpl"):
        if key in by_month:
            say(f"  {NAMES[key][1]:28s} " + " ".join(f"{v:5.2f}" for v in by_month[key]))
    peak_h = int(np.argmax(by_hour["snaive24"]))
    say(f"hardest hour for 'same hour yesterday': {peak_h}:00 local")

    # head to head by day: is the better model better on most days, and by how much
    T = ref["T"]
    uniq, inv = np.unique(T, return_inverse=True)
    daily = {}
    for key in ORDER:
        if key in runs:
            ape = np.abs(runs[key]["mean"] - actual) / actual
            daily[key] = np.bincount(inv, weights=np.nan_to_num(ape)) / np.bincount(inv)
    for a_, b_ in (("dhr", "gbm"), ("dhr", "fpl"), ("gbm", "fpl"), ("hw_mul168_da", "hw_mul168"), ("sarima", "hw_mul168_da")):
        if a_ in daily and b_ in daily:
            d = daily[a_] - daily[b_]
            se = d.std(ddof=1) / np.sqrt(len(d))
            say(f"daily MAPE, {NAMES[a_][1]} minus {NAMES[b_][1]}: {d.mean() * 100:+.2f} points (95% CI ±{1.96 * se * 100:.2f}), "
                f"{NAMES[a_][1]} better on {np.mean(d < 0) * 100:.0f}% of days")

    # the hardest days
    worst = np.argsort(-daily["dhr"])[:6]
    say("\nworst days for the harmonic regression (target day, its MAPE, boosted trees, FPL):")
    hol = {}
    for y in range(2025, 2027):
        from fcast import calendar as CAL
        hol.update(CAL.holidays(y))
    for i in worst:
        d0 = int(s.date[T[inv == i][0]]) + 1
        name = hol.get(dt.date.fromordinal(d0), "")
        say(f"  {dt.date.fromordinal(d0)} {name:24s} {daily['dhr'][i] * 100:5.1f}%  {daily['gbm'][i] * 100:5.1f}%  {daily['fpl'][i] * 100:5.1f}%")
    hd = np.array([dt.date.fromordinal(int(s.date[T[inv == i][0]]) + 1) in hol for i in range(len(uniq))])
    say(f"holidays in the test year: {hd.sum()}; mean MAPE on them: " + ", ".join(
        f"{NAMES[k][1]} {daily[k][hd].mean() * 100:.1f}%" for k in ("dhr", "gbm", "fpl", "snaive168")))
    # cold snap
    cs = [i for i in range(len(uniq)) if dt.date(2026, 1, 31) <= dt.date.fromordinal(int(s.date[T[inv == i][0]]) + 1) <= dt.date(2026, 2, 4)]
    if cs:
        say("cold snap, 31 Jan to 4 Feb 2026, mean MAPE: " + ", ".join(f"{NAMES[k][1]} {daily[k][cs].mean() * 100:.1f}%" for k in ("dhr", "gbm", "fpl", "sarima", "hw_mul168_da")))

    out["walk"] = {"scale": scale, "days": days, "table": table, "groups": GROUPS, "order": ORDER,
                   "short": {k: v[1] for k, v in NAMES.items()}, "by_hour": by_hour, "by_month": by_month}

    # learning curve: boosted trees trained on less history
    lp = RES / "learning.npz"
    if lp.exists():
        lr = EV.load(lp)
        sub = lr[next(iter(lr))]["target"]
        mask = np.isin(tg, sub)
        pts = []
        for k, run in sorted(lr.items(), key=lambda kv: int(kv[0].replace("gbm_last", ""))):
            pts.append((int(k.replace("gbm_last", "")), EV.score(run, s.demand, scale)["mase"]))
        full = EV.score(runs["gbm"], s.demand, scale, mask=mask)["mase"]
        n_full = int((s.date[test_first] - s.date[0]))
        pts.append((n_full, full))
        refs = {k: EV.score(runs[k], s.demand, scale, mask=mask)["mase"] for k in ("dhr", "hw_mul168_da", "sarima")}
        say("\nboosted trees by length of training history (MASE on every third test day): " +
            ", ".join(f"{d} days {v:.3f}" for d, v in pts) + "; same days: " +
            ", ".join(f"{NAMES[k][1]} {v:.3f}" for k, v in refs.items()))
        out["learning"] = {"days": [d for d, _ in pts], "gbm": [v for _, v in pts], "ref": refs}

    # files for the page
    keep = ["snaive24", "snaive168", "hw_mul168", "hw_mul168_da", "sarima", "dhr", "gbm", "fpl", "gbm_cal", "fpl_cal"]
    starts = np.r_[0, np.nonzero(np.diff(T))[0] + 1, len(T)]
    day_ord = [int(s.date[t]) + 1 for t in T[starts[:-1]]]
    prev = np.concatenate([s.demand[t - 72 : t] for t in T[starts[:-1]]])
    rnd = lambda x: [None if not np.isfinite(v) else int(round(v)) for v in x]
    web = {
        "days": day_ord, "off": starts.tolist(), "actual": rnd(actual), "fpl": rnd(s.fpl[tg]), "prev": rnd(prev),
        "holiday": [hol.get(dt.date.fromordinal(d), "") for d in day_ord],
        "f": {k: {f: rnd(runs[k][f]) for f in ("mean", "lo80", "hi80", "lo95", "hi95")} for k in keep if k in runs},
        "daily": {k: [round(float(v), 5) for v in daily[k]] for k in keep if k in daily},
    }
    (WEB / "walk.json").write_text(json.dumps(web, separators=(",", ":")))
    say(f"wrote data/web/walk.json ({(WEB / 'walk.json').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
