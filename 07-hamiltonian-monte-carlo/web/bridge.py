"""JSON endpoints the web page calls through the shared Pyodide worker."""

from __future__ import annotations

import json
import time

import numpy as np

from hmc import credit, diagnostics as D, samplers as S, targets as T
from hmc.integrators import euler, leapfrog

PLANE = {  # the 2-D targets for the hero, and the window each is drawn in
    "gaussian": (lambda: T.correlated_2d(0.95), [-3.5, 3.5, -3.5, 3.5]),
    "banana": (T.banana, [-6, 6, -3, 9]),
    "funnel": (lambda: T.funnel(2), [-12, 12, -8, 8]),
}
_cache: dict = {}


def _plane(name):
    if name not in _cache:
        make, box = PLANE[name]
        _cache[name] = (make(), box)
    return _cache[name]


def _credit(gradient):
    key = ("credit", gradient)
    if key not in _cache:
        _cache[key] = credit.target(gradient)
    return _cache[key]


def _r(a, digits=3):
    return np.round(np.asarray(a, float), digits).tolist()


def _umin(name):
    """U at the mode, approximately (the lowest point on a fine grid), so energies can be drawn from zero."""
    key = ("umin", name)
    if key not in _cache:
        t, (x0, x1, y0, y1) = _plane(name)
        xs, ys = np.linspace(x0, x1, 241), np.linspace(y0, y1, 241)
        best = np.inf
        for y in ys:
            for x in xs:
                best = min(best, t.potential(np.array([y, x]) if name == "funnel" else np.array([x, y])))
        _cache[key] = best
    return _cache[key]


def density(name: str, n: int = 140) -> dict:
    """−U on a grid over the target's window, for the contour map. The funnel is drawn with its
    coordinates swapped (x across, v up) so the neck points down."""
    t, (x0, x1, y0, y1) = _plane(name)
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    grid = np.empty((n, n))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            q = np.array([y, x]) if name == "funnel" else np.array([x, y])
            grid[i, j] = -t.potential(q)
    return {"box": [x0, x1, y0, y1], "n": n, "logp": _r(grid - grid.max(), 3)}


def chain2d(name: str, method: str, n_draws: int, seed: int, n_steps: int = 20, warmup: int = 300,
            step_size: float | None = None) -> dict:
    """A short chain on a 2-D target with every trajectory, for animating. Points are (x, y) as drawn."""
    t, _ = _plane(name)
    rng = np.random.default_rng(seed)
    kw = {"n_draws": n_draws, "n_warmup": warmup, "rng": rng}
    if method == "rwm":
        c = S.rwm(t, **kw)
        paths = None
    else:
        if step_size:
            kw.update(step_size=step_size)
        if method == "hmc":
            kw["n_steps"] = n_steps
        c = S.sample(t, method, trace=True, **kw)
        paths = c.trajectories
    flip = (lambda a: np.asarray(a)[..., ::-1]) if name == "funnel" else (lambda a: np.asarray(a))
    draws = flip(c.draws)
    moved = np.r_[True, np.any(np.diff(c.draws, axis=0) != 0, axis=1)]
    return {"draws": _r(draws), "accept": _r(c.accept), "moved": moved.tolist(), "divergent": c.divergent.tolist(),
            "paths": [_r(flip(p)) for p in paths] if paths is not None else None, "step_size": c.step_size,
            "grads": int(c.n_grad.sum()), "ess": [D.ess(c.draws[:, j]) for j in range(2)],
            "ms": c.seconds * 1000}


def flick(name: str, q: list[float], p: list[float], step_size: float, n_steps: int) -> dict:
    """One leapfrog trajectory from a chosen point and momentum, with the energy along the way."""
    t, _ = _plane(name)
    swap = name == "funnel"
    q = np.array(q[::-1] if swap else q, float)
    p = np.array(p[::-1] if swap else p, float)
    one = np.ones(2)
    g = t.potential_and_grad(q)[1]
    *_, qs, ps = leapfrog(q, p, g, step_size, n_steps, t.potential_and_grad, one, trajectory=True)
    U = np.array([t.potential(x) for x in qs]) - _umin(name)
    K = 0.5 * (ps**2).sum(1)
    if swap:
        qs = qs[:, ::-1]
    return {"path": _r(qs), "U": _r(U, 4), "K": _r(K, 4), "dH": float(U[-1] + K[-1] - U[0] - K[0])}


def phase(method: str, step_size: float, n_steps: int, n_points: int = 160) -> dict:
    """A disc of starting states for the pendulum H = ½p² − cos q, moved by leapfrog or Euler. Its area is
    conserved by Hamilton's flow; leapfrog keeps it exactly, Euler doesn't."""

    def pg(q):
        return -float(np.cos(q[0])), np.array([np.sin(q[0])])

    angles = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
    blob = np.column_stack([1.0 + 0.35 * np.cos(angles), 0.35 * np.sin(angles)])
    step = leapfrog if method == "leapfrog" else euler
    frames = [blob.copy()]
    pts = blob.copy()
    for _ in range(n_steps):
        nxt = []
        for q, p in pts:
            q1, p1, *_ = step(np.array([q]), np.array([p]), pg(np.array([q]))[1], step_size, 1, pg, np.ones(1))
            nxt.append([q1[0], p1[0]])
        pts = np.array(nxt)
        frames.append(pts)

    def area(poly):
        x, y = poly[:, 0], poly[:, 1]
        return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    return {"frames": [_r(f) for f in frames], "area": [area(f) for f in frames]}


def reverse(name: str, step_size: float, n_steps: int, seed: int) -> dict:
    """Run forward, flip the momentum, run forward again: the distance from the start."""
    t, _ = _plane(name)
    rng = np.random.default_rng(seed)
    q0 = t.exact(1, rng)[0]
    p0 = rng.standard_normal(2)
    one = np.ones(2)
    q1, p1, _, g1 = leapfrog(q0, p0, t.potential_and_grad(q0)[1], step_size, n_steps, t.potential_and_grad, one)
    q2, p2, _, _ = leapfrog(q1, -p1, g1, step_size, n_steps, t.potential_and_grad, one)
    return {"error": float(max(np.abs(q2 - q0).max(), np.abs(p2 + p0).max()))}


def credit_chain(method: str, n_draws: int, n_warmup: int, seed: int, gradient: str = "autodiff") -> dict:
    """One chain on the German credit posterior. Runs on a pool worker; the page runs four at once."""
    t = _credit(gradient)
    c = S.sample(t, method, n_draws=n_draws, n_warmup=n_warmup, rng=np.random.default_rng(seed))
    return {"draws": _r(c.draws, 4), "step_size": c.step_size, "divergences": c.divergences,
            "grads": int(c.n_grad.sum()), "seconds": c.seconds, "warmup_seconds": c.warmup_seconds,
            "accept": float(c.accept.mean())}


def summarize(chains: list[list[list[float]]]) -> dict:
    """Diagnostics over chains shaped (chains, draws, parameters)."""
    x = np.asarray(chains, float)
    labels = _credit("numpy").labels if x.shape[2] == 49 else None
    rows = D.summary(x, labels)
    return {"rows": rows, "rhat_max": max(r["rhat"] for r in rows), "ess_min": min(r["ess_bulk"] for r in rows)}


def funnel_chain(param: str, seed: int, n_draws: int = 1000, n_warmup: int = 600) -> dict:
    """NUTS on the 10-D funnel, centred or non-centred; returns (x₁, v) points and divergences."""
    t = T.funnel() if param == "centred" else T.funnel_noncentered()
    c = S.nuts(t, n_draws=n_draws, n_warmup=n_warmup, rng=np.random.default_rng(seed))
    draws = c.draws if param == "centred" else T.funnel_from_noncentered(c.draws)
    return {"x": _r(draws[:, 1]), "v": _r(draws[:, 0]), "divergent": c.divergent.tolist(),
            "divergences": c.divergences, "step_size": c.step_size, "seconds": c.seconds}


def funnel_rhat(vs: list[list[float]]) -> dict:
    v = np.asarray(vs, float)
    return {"rhat": D.rhat(v), "ess": D.ess(v), "q01": float(np.quantile(v, 0.01)), "sd": float(v.std())}


def warm() -> dict:
    t0 = time.perf_counter()
    _credit("autodiff")
    return {"ms": (time.perf_counter() - t0) * 1000}


ENDPOINTS = {"density": density, "chain2d": chain2d, "flick": flick, "phase": phase, "reverse": reverse,
             "credit_chain": credit_chain, "summarize": summarize, "funnel_chain": funnel_chain,
             "funnel_rhat": funnel_rhat, "warm": warm}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
