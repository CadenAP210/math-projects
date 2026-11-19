"""JSON endpoints the web page calls through the shared Pyodide worker."""

from __future__ import annotations

import json
import time

import numpy as np

from pricer import black_scholes as bs
from pricer import heston as H
from pricer import market
from pricer.ad_greeks import GREEKS, finite_difference, likelihood_ratio_gamma, pathwise
from pricer.binomial import crr_converged
from pricer.lsm import american
from pricer.monte_carlo import european
from pricer.pde import solve

STATE: dict = {}


def _clock(fn, *args, **kwargs):
    t = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, round((time.perf_counter() - t) * 1000, 1)


def price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call",
          style: str = "european", mc_draws: int = 200_000, nodes: int = 100) -> dict:
    """The same option three ways (European) or by PDE, regression Monte Carlo and a tree (American)."""
    rng = np.random.default_rng()
    pde, t_pde = _clock(solve, S, K, T, r, sigma, q, kind, american=style == "american", nodes_to_spot=nodes)
    curve = {"s": np.round(pde.s, 4).tolist(), "v": np.round(pde.v, 6).tolist()}
    out = {"pde": {"price": pde.price, "delta": pde.delta, "gamma": pde.gamma, "theta": pde.theta, "ms": t_pde,
                   "boundary": pde.boundary, "nodes": len(pde.s), "sweeps": pde.sweeps},
           "curve": curve}
    if style == "european":
        exact, t_exact = _clock(bs.price, S, K, T, r, sigma, q, kind)
        g = bs.greeks(S, K, T, r, sigma, q, kind)
        mc, t_mc = _clock(european, S, K, T, r, sigma, q, kind, n=mc_draws, method="both", rng=rng)
        out["closed"] = {"price": float(exact), "ms": t_exact, **{k: float(v) for k, v in g.items()}}
        out["mc"] = {"price": mc.price, "stderr": mc.stderr, "ms": t_mc, "draws": mc_draws}
    else:
        tree, t_tree = _clock(crr_converged, S, K, T, r, sigma, q, kind, american=True, steps=1000)
        lsm, t_lsm = _clock(american, S, K, T, r, sigma, q, kind, n=min(mc_draws, 60_000), steps=40, rng=rng)
        euro = float(bs.price(S, K, T, r, sigma, q, kind))
        out["closed"] = {"price": tree, "ms": t_tree, "label": "binomial tree", "european": euro}
        out["mc"] = {"price": lsm.price, "stderr": lsm.stderr, "ms": t_lsm, "draws": min(mc_draws, 60_000),
                     "european_same_paths": lsm.european}
    return out


def greeks(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call",
           draws: int = 100_000) -> dict:
    """Closed form against autodiff through the Monte Carlo paths and bump-and-reprice."""
    rng = np.random.default_rng()
    z = rng.standard_normal(draws)
    exact = bs.greeks(S, K, T, r, sigma, q, kind)
    ad, t_ad = _clock(pathwise, S, K, T, r, sigma, q, kind, z=z)
    fd, t_fd = _clock(finite_difference, S, K, T, r, sigma, q, kind, z=z, common=True)
    fresh = finite_difference(S, K, T, r, sigma, q, kind, z=z, rng=rng, common=False)
    rows = []
    for name in (*GREEKS, "gamma"):
        rows.append({
            "name": name,
            "closed": float(exact[name]),
            "autodiff": ad["gamma_pathwise" if name == "gamma" else name],
            "fd_common": fd[name],
            "fd_fresh": fresh[name],
        })
    rows[-1]["likelihood_ratio"] = likelihood_ratio_gamma(S, K, T, r, sigma, q, kind, z=z)
    return {"rows": rows, "ms_autodiff": t_ad, "ms_fd": t_fd, "draws": draws}


def chain() -> dict:
    c = market.load()
    STATE["chain"] = c
    shown = [e for e in c.expiries if e.T >= 0.04]
    return {
        "as_of": c.as_of,
        "spot": c.spot,
        "expiries": [{"expiry": e.expiry, "T": e.T, "r": e.r, "q": e.q, "forward": e.forward,
                      "strikes": e.strikes.tolist(), "vols": np.round(e.vols, 5).tolist(),
                      "spreads": np.round(e.spreads, 5).tolist()} for e in shown],
    }


def calibrate(per_expiry: int = 12) -> dict:
    c = STATE.get("chain") or market.load()
    quotes = c.quotes(max_per_expiry=per_expiry, min_T=0.04)
    fit, ms = _clock(H.calibrate, quotes, c.spot)
    STATE["fit"] = fit.params
    return {"params": H.as_dict(fit.params), "rmse_vol": fit.rmse_vol, "quotes": len(quotes), "ms": ms,
            "feller": fit.params.feller(), "evaluations": fit.iterations}


def smile(T: float, r: float, q: float, kmin: float, kmax: float, params: dict | None = None) -> dict:
    c = STATE.get("chain") or market.load()
    p = H.Params(**params) if params else STATE.get("fit", H.START)
    grid = np.linspace(kmin, kmax, 90)
    vols = H.implied_vols(c.spot, grid, T, r, q, p)
    return {"strikes": grid.tolist(), "vols": np.where(np.isnan(vols), None, np.round(vols, 6)).tolist()}


ENDPOINTS = {"price": price, "greeks": greeks, "chain": chain, "calibrate": calibrate, "smile": smile}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)), default=float)
