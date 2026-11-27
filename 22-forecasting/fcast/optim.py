"""Two small unconstrained minimisers, NumPy only: Nelder–Mead and BFGS with finite-difference gradients.

Constrained parameters (smoothing weights in (0, 1), stationary AR coefficients) are handled by the callers
with smooth transforms, so both methods only ever see the whole real line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Result:
    x: np.ndarray
    fun: float
    nfev: int
    nit: int
    converged: bool


def nelder_mead(f: Callable, x0, step: float = 0.5, tol: float = 1e-8, maxiter: int = 2000) -> Result:
    """Standard coefficients (reflect 1, expand 2, contract ½, shrink ½)."""
    x0 = np.asarray(x0, float)
    n = len(x0)
    simplex = np.vstack([x0] + [x0 + step * np.eye(n)[i] for i in range(n)])
    fs = np.array([f(s) for s in simplex])
    nfev = n + 1
    for it in range(maxiter):
        order = np.argsort(fs)
        simplex, fs = simplex[order], fs[order]
        if abs(fs[-1] - fs[0]) <= tol * (abs(fs[0]) + tol) and np.max(np.abs(simplex[1:] - simplex[0])) < 1e-6:
            return Result(simplex[0], float(fs[0]), nfev, it, True)
        c = simplex[:-1].mean(axis=0)
        xr = c + (c - simplex[-1])
        fr = f(xr)
        nfev += 1
        if fr < fs[0]:
            xe = c + 2 * (c - simplex[-1])
            fe = f(xe)
            nfev += 1
            simplex[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < fs[-2]:
            simplex[-1], fs[-1] = xr, fr
        else:
            inside = fr >= fs[-1]
            xc = c - 0.5 * (c - simplex[-1]) if inside else c + 0.5 * (xr - c)
            fc = f(xc)
            nfev += 1
            if fc < min(fr, fs[-1]):
                simplex[-1], fs[-1] = xc, fc
            else:
                simplex[1:] = simplex[0] + 0.5 * (simplex[1:] - simplex[0])
                fs[1:] = [f(s) for s in simplex[1:]]
                nfev += n
    i = int(np.argmin(fs))
    return Result(simplex[i], float(fs[i]), nfev, maxiter, False)


def grad(f: Callable, x: np.ndarray, fx: float | None = None, central: bool = True) -> tuple[np.ndarray, int]:
    h = 1e-6 * np.maximum(1.0, np.abs(x))
    g = np.zeros_like(x)
    calls = 0
    for i in range(len(x)):
        e = np.zeros_like(x)
        e[i] = h[i]
        if central:
            g[i] = (f(x + e) - f(x - e)) / (2 * h[i])
            calls += 2
        else:
            g[i] = (f(x + e) - fx) / h[i]
            calls += 1
    return g, calls


def bfgs(f: Callable, x0, gtol: float = 1e-5, maxiter: int = 200) -> Result:
    """Quasi-Newton with an Armijo backtracking line search and the usual curvature guard on the update."""
    x = np.asarray(x0, float).copy()
    n = len(x)
    H = np.eye(n)
    fx = f(x)
    g, nfev = grad(f, x)
    nfev += 1
    for it in range(maxiter):
        if np.max(np.abs(g)) < gtol:
            return Result(x, float(fx), nfev, it, True)
        d = -H @ g
        if g @ d >= 0:  # not a descent direction; restart from steepest descent
            H = np.eye(n)
            d = -g
        t, slope = 1.0, float(g @ d)
        while True:
            xn = x + t * d
            fn = f(xn)
            nfev += 1
            if np.isfinite(fn) and fn <= fx + 1e-4 * t * slope:
                break
            t *= 0.5
            if t < 1e-12:
                return Result(x, float(fx), nfev, it, False)
        gn, c = grad(f, xn)
        nfev += c
        s, y = xn - x, gn - g
        sy = float(s @ y)
        if sy > 1e-12:
            if it == 0:
                H = np.eye(n) * sy / float(y @ y)
            rho = 1 / sy
            I = np.eye(n)
            H = (I - rho * np.outer(s, y)) @ H @ (I - rho * np.outer(y, s)) + rho * np.outer(s, s)
        if abs(fx - fn) < 1e-12 * max(1.0, abs(fx)) and np.max(np.abs(s)) < 1e-9:
            x, fx, g = xn, fn, gn
            return Result(x, float(fx), nfev, it + 1, True)
        x, fx, g = xn, fn, gn
    return Result(x, float(fx), nfev, maxiter, False)


def logistic(u):
    return 1 / (1 + np.exp(-np.clip(u, -700, 700)))


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))
