"""Produce every figure and number in the README: python scripts/analyze.py

1. The three-way agreement table: closed form, Crank-Nicolson and Monte Carlo for European
   options; PDE with projected SOR, Longstaff-Schwartz and a binomial tree for American puts.
2. Convergence: Monte Carlo standard error against N (slope -1/2) for four estimators, and the PDE
   error against grid size (slope -2) with and without the two smoothing steps.
3. Heston calibrated to the saved SPY chain: the smile by expiry, fitted against market, and
   the parameters from several starting points.
4. Greeks: autodiff pathwise, finite differences with and without common random numbers, and
   the closed form; gamma by pathwise (exactly 0) and by likelihood ratio.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pricer import black_scholes as bs  # noqa: E402
from pricer import heston as H  # noqa: E402
from pricer import market  # noqa: E402
from pricer.ad_greeks import GREEKS, finite_difference, likelihood_ratio_gamma, pathwise  # noqa: E402
from pricer.binomial import crr_converged  # noqa: E402
from pricer.lsm import american  # noqa: E402
from pricer.monte_carlo import european  # noqa: E402
from pricer.pde import solve  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
INK = "#1f2421"
COLOURS = {"plain": "#9a958c", "antithetic": "#b5651d", "control": "#2f6f8f", "both": "#1f2421"}
S, R, Q, SIG = 100.0, 0.04, 0.01, 0.25


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def agreement(metrics):
    rows = []
    rng = np.random.default_rng(1)
    for K in (80.0, 100.0, 120.0):
        for T in (0.25, 1.0, 2.0):
            for kind in ("call", "put"):
                exact = float(bs.price(S, K, T, R, SIG, Q, kind))
                pde = solve(S, K, T, R, SIG, Q, kind, nodes_to_spot=400).price
                mc = european(S, K, T, R, SIG, Q, kind, n=1_000_000, method="both", rng=rng)
                rows.append({"kind": kind, "K": K, "T": T, "closed_form": round(exact, 6), "pde": round(pde, 6),
                             "monte_carlo": round(mc.price, 6), "mc_stderr": round(mc.stderr, 6),
                             "pde_error": abs(pde - exact), "mc_z": round((mc.price - exact) / mc.stderr, 2)})
    amer = []
    for K in (90.0, 100.0, 110.0):
        for T in (0.5, 1.0):
            t = time.time()
            pde = solve(S, K, T, R, SIG, Q, "put", american=True, nodes_to_spot=200)
            t_pde = time.time() - t
            lsm = american(S, K, T, R, SIG, Q, "put", n=200_000, steps=50, rng=rng)
            tree = crr_converged(S, K, T, R, SIG, Q, "put")
            euro = float(bs.price(S, K, T, R, SIG, Q, "put"))
            amer.append({"K": K, "T": T, "european": round(euro, 5), "pde_psor": round(pde.price, 5),
                         "lsm": round(lsm.price, 5), "lsm_stderr": round(lsm.stderr, 5), "binomial": round(tree, 5),
                         "premium_pde": round(pde.price - euro, 5), "premium_lsm": round(lsm.price - lsm.european, 5),
                         "boundary": pde.boundary, "pde_seconds": round(t_pde, 2)})
    metrics["european"] = {"rows": rows, "max_pde_error": max(r["pde_error"] for r in rows),
                           "max_abs_mc_z": max(abs(r["mc_z"]) for r in rows)}
    metrics["american"] = amer
    print("european: max PDE error", metrics["european"]["max_pde_error"], "max |z|", metrics["european"]["max_abs_mc_z"])
    for a in amer:
        print("american", a)


def convergence(metrics):
    K, T = 105.0, 0.75
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4))
    exact = float(bs.price(S, K, T, R, SIG, Q, "call"))
    ns = (2 ** np.arange(10, 21)).astype(int)
    mc_out = {}
    for method, colour in COLOURS.items():
        errs = [european(S, K, T, R, SIG, Q, "call", n=int(n), method=method, rng=np.random.default_rng(7)).stderr
                for n in ns]
        slope = np.polyfit(np.log(ns), np.log(errs), 1)[0]
        mc_out[method] = {"slope": round(float(slope), 3), "stderr_at_1e6": float(np.interp(1e6, ns, errs))}
        ax.loglog(ns, errs, "o-", ms=3.5, lw=1.5, color=colour, label=f"{method}  (slope {slope:.2f})")
    ax.set_xlabel("normal draws, N")
    ax.set_ylabel("standard error of the price")
    ax.set_title("Monte Carlo: error falls as 1/√N", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    base = mc_out["plain"]["stderr_at_1e6"]
    for v in mc_out.values():
        v["variance_vs_plain"] = round((v["stderr_at_1e6"] / base) ** 2, 4)

    put_exact = float(bs.price(S, K, T, R, SIG, Q, "put"))
    grids = np.array([20, 28, 40, 57, 80, 113, 160, 226, 320, 452])
    pde_out = {}
    for label, smooth, rann, colour in (("cell-averaged payoff + Rannacher start", True, True, INK),
                                       ("raw payoff, Crank-Nicolson only", False, False, "#b5651d")):
        errs = [abs(solve(S, K, T, R, SIG, Q, "put", nodes_to_spot=int(n), smooth=smooth, rannacher=rann).price - put_exact)
                for n in grids]
        slope = np.polyfit(np.log(grids), np.log(errs), 1)[0]
        pde_out[label] = {"slope": round(float(slope), 3), "errors": errs}
        bx.loglog(grids, errs, "o-", ms=3.5, lw=1.5, color=colour, label=f"{label}  (fit slope {slope:.2f})")
    bx.loglog(grids, pde_out["cell-averaged payoff + Rannacher start"]["errors"][0] * (grids[0] / grids) ** 2,
              color=INK, lw=0.8, ls=(0, (2, 3)), label="slope −2")
    bx.set_xlabel("grid nodes between 0 and the spot (time steps alike)")
    bx.set_ylabel("|PDE price − closed form|")
    bx.set_title("Crank–Nicolson: second order once the kink is tamed", loc="left", fontsize=10)
    bx.legend(frameon=False, fontsize=8)
    for a in (ax, bx):
        tidy(a)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=160)
    plt.close(fig)
    metrics["convergence"] = {"monte_carlo": mc_out, "pde": {k: {"slope": v["slope"]} for k, v in pde_out.items()}}
    print("convergence", metrics["convergence"])


def smile(metrics):
    chain = market.load()
    quotes = chain.quotes(max_per_expiry=12, min_T=0.04)
    t = time.time()
    fit = H.calibrate(quotes, chain.spot)
    seconds = time.time() - t
    starts = [H.START, H.Params(0.02, 1.0, 0.03, 0.3, -0.3), H.Params(0.08, 6.0, 0.08, 1.0, -0.9)]
    others = [H.calibrate(quotes, chain.spot, start=s) for s in starts[1:]]
    shown = [e for e in chain.expiries if e.T >= 0.04]
    picks = [shown[i] for i in np.unique(np.linspace(0, len(shown) - 1, 6).round().astype(int))]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
    per_expiry = []
    for ax, e in zip(axes.flat, picks):
        k = np.log(e.strikes / e.forward)
        ax.errorbar(k, e.vols * 100, yerr=e.spreads * 50, fmt="o", ms=2.6, color="#9a958c", ecolor="#cfcac0",
                    elinewidth=1, label="market mid (bar: bid–ask)")
        grid = np.linspace(e.strikes.min(), e.strikes.max(), 120)
        model = H.implied_vols(chain.spot, grid, e.T, e.r, e.q, fit.params)
        ax.plot(np.log(grid / e.forward), model * 100, color="#2f6f8f", lw=1.8, label="Heston, calibrated")
        ax.set_title(f"{e.expiry}  ({e.T * 365:.0f} days)", loc="left", fontsize=9)
        ax.axvline(0, color="#cfcac0", lw=0.8)
        tidy(ax)
    for e in shown:
        model = H.implied_vols(chain.spot, e.strikes, e.T, e.r, e.q, fit.params)
        per_expiry.append({"expiry": e.expiry, "days": round(e.T * 365), "quotes": len(e.strikes),
                           "rmse_vol_points": round(float(np.sqrt(np.nanmean((model - e.vols) ** 2))) * 100, 3)})
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel("log-moneyness, ln(K / F)")
    for ax in axes[:, 0]:
        ax.set_ylabel("implied volatility, %")
    fig.suptitle(f"SPY, close of {chain.as_of[:10]}: one set of five Heston parameters for every expiry",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "smile.png", dpi=160)
    plt.close(fig)
    metrics["heston"] = {
        "as_of": chain.as_of, "spot": chain.spot, "quotes_used": len(quotes), "expiries": len(shown),
        "params": H.as_dict(fit.params), "rmse_vol_points": round(fit.rmse_vol * 100, 3), "seconds": round(seconds, 2),
        "feller_ratio": round(fit.params.feller(), 3),
        "other_starts": [{"params": H.as_dict(o.params), "rmse_vol_points": round(o.rmse_vol * 100, 3)} for o in others],
        "per_expiry": per_expiry,
        "dividend_yields": {e.expiry: round(e.q, 4) for e in chain.expiries},
    }
    print("heston", {k: v for k, v in metrics["heston"].items() if k not in ("per_expiry", "dividend_yields")})


def greeks(metrics):
    K, T = 105.0, 0.75
    exact = bs.greeks(S, K, T, R, SIG, Q, "call")
    n = 1_000_000
    t = time.time()
    ad = pathwise(S, K, T, R, SIG, Q, "call", n=n, rng=np.random.default_rng(11))
    ad_seconds = time.time() - t
    crn = finite_difference(S, K, T, R, SIG, Q, "call", n=n, rng=np.random.default_rng(12), common=True)
    fresh = finite_difference(S, K, T, R, SIG, Q, "call", n=n, rng=np.random.default_rng(13), common=False)
    lr = likelihood_ratio_gamma(S, K, T, R, SIG, Q, "call", n=n, rng=np.random.default_rng(14))
    table = {}
    for name in GREEKS:
        table[name] = {"closed_form": round(float(exact[name]), 5),
                       "autodiff": [round(ad[name]["value"], 5), round(ad[name]["stderr"], 5)],
                       "fd_common": [round(crn[name]["value"], 5), round(crn[name]["stderr"], 5)],
                       "fd_fresh": [round(fresh[name]["value"], 5), round(fresh[name]["stderr"], 5)]}
    table["gamma"] = {"closed_form": round(float(exact["gamma"]), 6),
                      "autodiff_pathwise": ad["gamma_pathwise"]["value"],
                      "likelihood_ratio": [round(lr["value"], 6), round(lr["stderr"], 6)],
                      "fd_common": [round(crn["gamma"]["value"], 6), round(crn["gamma"]["stderr"], 6)],
                      "fd_fresh": [round(fresh["gamma"]["value"], 6), round(fresh["gamma"]["stderr"], 6)]}
    metrics["greeks"] = {"paths": n, "autodiff_seconds": round(ad_seconds, 2), "table": table}
    print("greeks", json.dumps(table))


def main():
    OUT.mkdir(exist_ok=True)
    metrics = {}
    agreement(metrics)
    convergence(metrics)
    smile(metrics)
    greeks(metrics)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
