"""Steps 3 and 4: the Black-Scholes PDE by Crank-Nicolson, European and American.

In time to expiry tau = T - t the PDE reads V_tau = L V, with
    L V = 1/2 sigma^2 S^2 V_SS + (r - q) S V_S - r V,
discretised on an even grid S_i = i dS by central differences, which makes L tridiagonal.
Crank-Nicolson averages the explicit and implicit steps:
    (I - dt/2 L) V^{n+1} = (I + dt/2 L) V^n,
second-order in both dS and dt and unconditionally stable. Each step is one tridiagonal solve,
done by the Thomas algorithm in O(M).

Two details keep it second-order on an option, whose payoff has a kink:
- The payoff at each node is its average over the node's cell. A kink between nodes otherwise
  makes the error jump around as the grid moves relative to the strike.
- Rannacher start: the first two Crank-Nicolson steps are replaced by four implicit-Euler
  half-steps. Crank-Nicolson barely damps the highest frequencies, so the kink would otherwise
  ring as oscillations in gamma near the strike.

American options must also stay above the payoff, a linear complementarity problem at each step:
    A V >= b,  V >= g,  (A V - b) . (V - g) = 0.
Projected SOR solves it: Gauss-Seidel sweeps with over-relaxation, each update clipped to g.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PSOR_OMEGA = 1.6  # measured best on a one-year put: 2,751 sweeps against 7,357 for plain Gauss-Seidel
PSOR_TOL = 1e-10
PSOR_MAX_SWEEPS = 10_000


@dataclass
class Grid:
    price: float
    delta: float
    gamma: float
    theta: float
    s: np.ndarray  # nodes
    v: np.ndarray  # values at tau = T
    boundary: float | None = None  # early-exercise boundary at t = 0 (American only)
    sweeps: int = 0  # PSOR sweeps used in total


def thomas(lower, diag, upper, rhs):
    """Solve a tridiagonal system: lower[i] x[i-1] + diag[i] x[i] + upper[i] x[i+1] = rhs[i].

    Forward elimination then back substitution; stable without pivoting when the matrix is
    diagonally dominant, which (I - dt/2 L) is.
    """
    n = len(diag)
    c = np.empty(n)
    d = np.empty(n)
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        m = diag[i] - lower[i] * c[i - 1]
        c[i] = upper[i] / m if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / m
    x = np.empty(n)
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def cell_average_payoff(s, ds, K, kind):
    """The payoff averaged over [s - ds/2, s + ds/2], exactly. Equals the payoff away from the strike."""
    a, b = s - ds / 2, s + ds / 2
    a = np.maximum(a, 0.0)
    width = b - a
    if kind == "call":
        lo = np.maximum(a, K)
        integral = np.where(b > K, 0.5 * ((b - K) ** 2 - (lo - K) ** 2), 0.0)
    else:
        hi = np.minimum(b, K)
        integral = np.where(a < K, 0.5 * ((K - a) ** 2 - (K - hi) ** 2), 0.0)
    return integral / width


def solve(S, K, T, r, sigma, q=0.0, kind="call", american=False, nodes_to_spot=100, steps=None,
          s_max_factor=None, rannacher=True, smooth=True, omega=None):
    """Price on a grid with dS = S / nodes_to_spot, so the spot is a node; dt = T / steps.

    The grid reaches s_max = S * s_max_factor; by default far enough that the far boundary
    sits about 6 standard deviations out, where its value is known to rounding error.
    """
    if s_max_factor is None:
        s_max_factor = max(np.exp((r - q) * T + 6 * sigma * np.sqrt(T)), 1.5 * K / S)
    ds = S / nodes_to_spot
    m = int(np.ceil(S * s_max_factor / ds))
    s = ds * np.arange(m + 1)
    steps = steps or nodes_to_spot
    dt = T / steps

    payoff = (np.maximum(s - K, 0.0) if kind == "call" else np.maximum(K - s, 0.0))
    v = cell_average_payoff(s, ds, K, kind) if smooth else payoff.copy()
    v[0] = payoff[0]
    exercise = payoff  # what exercising now pays

    # L as three diagonals over the interior nodes i = 1..m-1, where S_i = i ds.
    i = np.arange(1, m)
    a = 0.5 * sigma**2 * i**2
    b = 0.5 * (r - q) * i
    lower = a - b
    diag = -2 * a - r
    upper = a + b

    def bounds(tau):
        if kind == "call":
            return 0.0, s[-1] * np.exp(-q * tau) - K * np.exp(-r * tau)
        low = K if american else K * np.exp(-r * tau)
        return low, 0.0

    sweeps = 0
    schedule = [dt / 2] * 4 + [dt] * (steps - 2) if rannacher and steps >= 2 else [dt] * steps
    tau = 0.0
    previous = v.copy()
    for k, h in enumerate(schedule):
        theta_w = 1.0 if (rannacher and k < 4) else 0.5  # 1: implicit Euler, 0.5: Crank-Nicolson
        tau_new = tau + h
        lo_old, hi_old = bounds(tau)
        lo_new, hi_new = bounds(tau_new)
        v[0], v[-1] = lo_old, hi_old
        # Right side: (I + (1 - theta) h L) v, plus the boundary terms of the implicit part.
        e = (1 - theta_w) * h
        rhs = v[1:-1] + e * (lower * v[:-2] + diag * v[1:-1] + upper * v[2:])
        rhs[0] += theta_w * h * lower[0] * lo_new
        rhs[-1] += theta_w * h * upper[-1] * hi_new
        al, ad, au = -theta_w * h * lower, 1 - theta_w * h * diag, -theta_w * h * upper
        previous = v.copy()
        if american:
            interior, used = psor(al, ad, au, rhs, exercise[1:-1], v[1:-1], omega or PSOR_OMEGA)
            sweeps += used
        else:
            interior = thomas(al, ad, au, rhs)
        v = np.concatenate([[lo_new], interior, [hi_new]])
        tau = tau_new

    j = nodes_to_spot
    delta = (v[j + 1] - v[j - 1]) / (2 * ds)
    gamma = (v[j + 1] - 2 * v[j] + v[j - 1]) / ds**2
    theta = -(v[j] - previous[j]) / schedule[-1]
    boundary = None
    if american:
        # The largest (put) or smallest (call) node where holding is worth no more than exercising.
        held = v - exercise > 1e-9 * K
        if kind == "put":
            exercised = np.flatnonzero(~held & (s < K) & (s > 0))
            boundary = float(s[exercised.max()]) if len(exercised) else None
        else:
            exercised = np.flatnonzero(~held & (s > K))
            boundary = float(s[exercised.min()]) if len(exercised) else None
    return Grid(float(v[j]), float(delta), float(gamma), float(theta), s, v, boundary, sweeps)


def psor(lower, diag, upper, rhs, floor, guess, omega=PSOR_OMEGA, tol=PSOR_TOL):
    """Projected SOR for the tridiagonal complementarity problem; returns the solution and sweeps used.

    Gauss-Seidel is sequential by nature, so the sweep is a plain Python loop; it runs on Python
    floats in lists because indexing NumPy arrays one element at a time is several times slower.
    """
    lo, dg, up, b, g = (a.tolist() for a in (lower, diag, upper, rhs, floor))
    x = np.maximum(guess, floor).tolist()
    n = len(x)
    for sweep in range(1, PSOR_MAX_SWEEPS + 1):
        change = 0.0
        prev = 0.0  # x[i - 1], already updated this sweep
        for i in range(n):
            right = up[i] * x[i + 1] if i < n - 1 else 0.0
            xi = x[i]
            new = xi + omega * ((b[i] - lo[i] * prev - right) / dg[i] - xi)
            if new < g[i]:
                new = g[i]
            d = new - xi if new > xi else xi - new
            if d > change:
                change = d
            x[i] = new
            prev = new
        if change < tol:
            return np.array(x), sweep
    return np.array(x), PSOR_MAX_SWEEPS
