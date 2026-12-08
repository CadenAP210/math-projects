"""The experiments behind every number in the README and on the page. scripts/analyze.py runs them all."""

from __future__ import annotations

import numpy as np

from flow import lbm
from flow import stable as S

# Ghia, Ghia & Shin (1982), Table I: u along the vertical centreline of the cavity at Re = 100
GHIA_Y = np.array([1.0, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5, 0.4531, 0.2813, 0.1719,
                   0.1016, 0.0703, 0.0625, 0.0547, 0.0])
GHIA_U = np.array([1.0, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090,
                   -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.0])


def williamson_st(re):
    """Williamson (1988): parallel shedding behind a circular cylinder, 49 < Re < 178."""
    return -3.3265 / re + 0.1816 + 1.6e-4 * re


def fit_order(h, e):
    """Slope of log e against log h."""
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


# ------------------------------------------------------------------ stable fluids


def projection_check(n=64, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for box in (False, True):
        g = S.Grid(n, box)
        u, v = rng.normal(size=(2, n, n))
        a, b = g.project(u, v)
        a2, b2 = g.project(a, b)
        removed_u, removed_v = u - a, v - b
        # the removed part is a gradient, so it is orthogonal to the kept part (energy splits exactly)
        cross = float(np.mean(a * removed_u + b * removed_v)) if not box else None
        out["box" if box else "periodic"] = {
            "div_before": float(np.abs(g.divergence(u, v)).max()),
            "div_after": float(np.abs(g.divergence(a, b)).max()),
            "idempotent": float(max(np.abs(a2 - a).max(), np.abs(b2 - b).max())),
            "energy_before": g.energy(u, v), "energy_after": g.energy(a, b),
            "orthogonality": cross,
        }
    # The spectral divergence is zero by construction; central differences, a different discrete operator,
    # see a small leftover that shrinks as the field gets smoother. Measured on a smooth projected field.
    g = S.Grid(n, True)
    sx, sy = np.sin(3 * np.pi * g.X) * np.cos(np.pi * g.Y), np.cos(2 * np.pi * g.X) * np.sin(np.pi * g.Y) ** 2
    u, v = g.project(sx, sy)
    out["fd_divergence_smooth"] = float(np.abs(g.divergence_fd(u, v)).max() / np.abs(u).max())
    return out


def taylor_green_decay(n, scheme, cfl, t_end=0.5, nu=0.0):
    """Energy decay of the Taylor–Green vortex; returns the effective viscosity and the excess over nu."""
    f = S.taylor_green(n, scheme=scheme, nu=nu)
    e0 = f.grid.energy(f.u, f.v)
    dt = cfl / n
    steps = int(round(t_end / dt))
    for _ in range(steps):
        f.step(dt)
    rate = -np.log(f.grid.energy(f.u, f.v) / e0) / (steps * dt)
    nu_eff = rate / (2 * 8 * np.pi**2)
    return {"n": n, "scheme": scheme, "cfl": cfl, "nu_eff": float(nu_eff), "nu_num": float(nu_eff - nu)}


def numerical_viscosity():
    grid = [taylor_green_decay(n, s, 0.5) for s in ("linear", "maccormack", "maccormack_unlimited")
            for n in (32, 64, 128)]
    time = [taylor_green_decay(128, s, c, t_end=0.25) for s in ("linear", "maccormack_unlimited")
            for c in (1.0, 0.5, 0.25, 0.125)]
    orders = {}
    for s in ("linear", "maccormack", "maccormack_unlimited"):
        rows = [r for r in grid if r["scheme"] == s]
        orders[s] = fit_order([1 / r["n"] for r in rows], [r["nu_num"] for r in rows])
    dt_orders = {}
    for s in ("linear", "maccormack_unlimited"):
        rows = [r for r in time if r["scheme"] == s]
        dt_orders[s] = fit_order([r["cfl"] for r in rows], [r["nu_num"] for r in rows])
    with_nu = taylor_green_decay(64, "maccormack_unlimited", 0.25, t_end=0.25, nu=0.01)
    return {"grid": grid, "time": time, "order_h": orders, "order_dt": dt_orders, "with_viscosity": with_nu}


def advection_order():
    """A smooth bump carried once around the torus by a uniform wind: max error against the exact translate."""
    rows = []
    for scheme in ("linear", "maccormack", "maccormack_unlimited"):
        for n in (32, 64, 128):
            g = S.Grid(n)
            u = np.ones((n, n))
            v = 0.5 * np.ones((n, n))
            q = np.sin(2 * np.pi * g.X) * np.cos(2 * np.pi * g.Y)
            dt = 0.37 / n
            steps = int(round(1 / dt))
            for _ in range(steps):
                q = g.advect([q], u, v, dt, scheme)[0]
            t = steps * dt
            exact = np.sin(2 * np.pi * (g.X - t)) * np.cos(2 * np.pi * (g.Y - 0.5 * t))
            rows.append({"scheme": scheme, "n": n, "err": float(np.abs(q - exact).max())})
    orders = {s: fit_order([1 / r["n"] for r in rows if r["scheme"] == s], [r["err"] for r in rows if r["scheme"] == s])
              for s in ("linear", "maccormack", "maccormack_unlimited")}
    return {"rows": rows, "order": orders}


def unconditional_stability(n=64, cfl=8.0, steps=60, seed=1):
    """Random swirls stepped at eight cells per step: energy never rises and nothing blows up."""
    rng = np.random.default_rng(seed)
    f = S.Fluid(n, box=True, dyes=0)
    f.u, f.v = f.grid.project(*rng.normal(size=(2, n, n)))
    dt = cfl * f.grid.h / np.max(np.hypot(f.u, f.v))
    energy = [f.grid.energy(f.u, f.v)]
    for _ in range(steps):
        f.step(dt)
        energy.append(f.grid.energy(f.u, f.v))
    energy = np.array(energy)
    return {"cfl": cfl, "energy": energy.tolist(), "max_rise": float(np.max(np.diff(energy))),
            "finite": bool(np.isfinite(energy).all())}


# ------------------------------------------------------------------ lattice Boltzmann


def poiseuille_sweep(ny=16, force=1e-6, taus=(0.55, 0.6, 0.7, 0.8, 0.5 + np.sqrt(3 / 16), 1.0, 1.2, 1.6)):
    """Steady channel flow at several τ: the profile is the exact parabola plus a constant slip,
    u_slip = F (16τ² − 16τ + 1) / (24ν), which vanishes at τ = ½ + √(3/16)."""
    rows = []
    for tau in taus:
        nu = lbm.nu_for(tau)
        lat = lbm.channel(ny, tau, force)
        settle = int(6 * ny * ny / nu) + 2000
        lat.step(settle)
        u = lat.velocity()[0][1:-1, 1]
        exact = lbm.poiseuille_exact(ny, tau, force)
        slip = float(np.mean(u - exact))
        pred = force * (16 * tau**2 - 16 * tau + 1) / (24 * nu)
        rows.append({"tau": float(tau), "rel_err": float(np.max(np.abs(u - exact)) / exact.max()),
                     "slip": slip, "slip_pred": float(pred),
                     "shape_err": float(np.max(np.abs(u - exact - slip)) / exact.max()),
                     "profile": (u / exact.max()).tolist() if abs(tau - 0.6) < 1e-9 or abs(tau - 1.6) < 1e-9 else None})
    return {"ny": ny, "force": force, "rows": rows, "tau_exact": 0.5 + np.sqrt(3 / 16)}


def lbm_taylor_green(taus=(0.55, 0.6, 0.8, 1.0, 1.5), sizes=(32, 64, 128), u0=0.02):
    """Decay rate of the lattice Taylor–Green vortex against ν = (τ − ½)/3."""
    rows = []
    for n in sizes:
        for tau in taus:
            lat = lbm.taylor_green(n, tau, u0)
            k2 = 2 * (2 * np.pi / n) ** 2
            nu = lbm.nu_for(tau)

            def energy():
                ux, uy = lat.velocity()
                return 0.5 * np.mean(ux * ux + uy * uy)

            e0 = energy()
            steps = max(20, int(round(0.5 / (2 * nu * k2))))  # until the energy has fallen to about e^-0.5
            lat.step(steps)
            measured = -np.log(energy() / e0) / steps / (2 * k2)
            rows.append({"n": n, "tau": tau, "nu": nu, "nu_measured": float(measured), "rel": float(measured / nu - 1)})
    return {"u0": u0, "rows": rows}


def cavity(n, re=100.0, lid=0.1, tol=1e-7, chunk=250, max_steps=200_000):
    lat = lbm.cavity(n, lbm.tau_for(lid * n / re), lid)
    prev = None
    while lat.time < max_steps:
        lat.step(chunk)
        ux, _ = lat.velocity()
        if prev is not None and np.abs(ux - prev).max() < tol * lid:
            break
        prev = ux.copy()
    ux, uy = lat.velocity()
    col = 0.5 * (ux[1:-1, n // 2] + ux[1:-1, n // 2 + 1]) / lid
    y = (np.arange(n) + 0.5) / n
    yy = np.concatenate([[0.0], y, [1.0]])
    cc = np.concatenate([[0.0], col, [1.0]])
    err = np.interp(GHIA_Y, yy, cc) - GHIA_U
    # stream function by integrating u up each column; its minimum is the primary vortex centre
    psi = np.cumsum(ux[1:-1, 1:-1], axis=0) / lid / n
    j, i = np.unravel_index(np.argmin(psi), psi.shape)
    return {"n": n, "re": re, "steps": int(lat.time), "max_err": float(np.abs(err).max()),
            "rms_err": float(np.sqrt(np.mean(err**2))), "y": y.tolist(), "u": col.tolist(),
            "vortex": [float((i + 0.5) / n), float((j + 0.5) / n)], "psi_min": float(psi.min()),
            "tau": float(lat.tau)}


def cylinder(diameter=12, re=100.0, width=16, upstream=12.0, u=0.08, steps=None):
    """Flow past a cylinder; Strouhal number from the zero crossings of the cross-stream velocity 4 D behind it."""
    d = int(diameter)
    nx, ny = int((upstream + 19.2) * d), int(width * d)
    cx, cy = upstream * d, ny / 2
    lat = lbm.cylinder_tunnel(nx, ny, d, re, u, cx=cx, cy=cy)
    steps = int(steps or 1800 * d)
    px, py = int(cx + 4 * d), int(cy)
    sig, fx, fy = np.empty(steps), np.empty(steps), np.empty(steps)
    for k in range(steps):
        lat.step()
        col = lat.f[:, py, px]
        sig[k] = col @ lbm.CY / col.sum()
        fx[k], fy[k] = lat.obstacle_force()
    half = steps // 2
    s = sig[half:] - sig[half:].mean()
    z = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    tz = z + (-s[z]) / (s[z + 1] - s[z])
    period = float(np.mean(np.diff(tz)))
    q = 0.5 * u * u * d
    return {"diameter": d, "re": re, "width": width, "upstream": upstream, "u": u, "tau": float(lat.tau),
            "steps": steps, "st": d / (period * u), "periods": int(len(tz) - 1),
            "st_ref": williamson_st(re), "cd": float(fx[half:].mean() / q),
            "cl_amp": float((fy[half:].max() - fy[half:].min()) / 2 / q),
            "probe": (sig[-4 * int(period):] / u).tolist()[::4]}


CYLINDER_CASES = [
    {"diameter": 12},
    {"diameter": 8},
    {"diameter": 16},
    {"diameter": 12, "width": 8},
    {"diameter": 12, "width": 32},
    {"diameter": 12, "upstream": 4.8},
    {"diameter": 12, "upstream": 24.0},
    {"diameter": 12, "re": 60.0},
    {"diameter": 12, "re": 150.0},
]


def _cylinder_case(kw):
    return cylinder(**kw)
