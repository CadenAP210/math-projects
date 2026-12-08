"""What the page calls. Python runs both solvers; the page only draws the fields it is sent.

Fields travel as base64 bytes, one byte per cell, so a 128 × 128 tank costs 22 kB a frame rather than a JSON list.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np

from flow import lbm
from flow import stable as S

ROOT = Path(__file__).resolve().parents[1]
_T: dict = {}  # the ink tank
_W: dict = {}  # the wind tunnel


def metrics():
    return json.loads((ROOT / "data/web/metrics.json").read_text())


def _b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def _signed(a, scale):
    """Map a signed field to bytes with 128 at zero and ±scale at the ends."""
    return np.clip(128 + 127 * a / scale, 0, 255)


# ====================================================================== ink tank (stable fluids)

PRESETS = ("still", "shear", "vortices", "taylor_green")


def tank_new(n=128, box=True, scheme="maccormack", nu=0.0, kappa=0.0, confinement=0.0, buoyancy=0.0, preset="still"):
    f = S.Fluid(int(n), box=bool(box), nu=float(nu), kappa=float(kappa), scheme=scheme, dyes=3,
                confinement=float(confinement), buoyancy=float(buoyancy))
    _T.clear()
    _T.update(f=f, wscale=1.0)
    _preset(f, preset)
    return tank_frame("dye")


def _preset(f, name):
    g = f.grid
    X, Y = g.X, g.Y
    if name == "shear":
        # a band sliding right through fluid sliding left, with a small wobble: both of its edges roll up by the
        # Kelvin–Helmholtz instability. Two smooth layers, because on the torus one would wrap into a sharp step.
        d = 0.025
        f.u = 0.5 * (np.tanh((Y - 0.25) / d) - np.tanh((Y - 0.75) / d)) - 0.5
        f.v = 0.03 * np.sin(4 * np.pi * X) * (np.exp(-((Y - 0.25) / 0.06) ** 2) - np.exp(-((Y - 0.75) / 0.06) ** 2))
        inside = (Y > 0.25) & (Y < 0.75)
        stripes = np.sin(20 * np.pi * Y) > -0.2
        f.dye[1] = inside * stripes * 0.9
        f.dye[0] = ~inside * stripes * 0.9
    elif name == "vortices":
        for (x, y, s, d) in ((0.35, 0.5, 1, 0), (0.65, 0.5, 1, 1), (0.5, 0.25, -1, 2)):
            r2 = (X - x) ** 2 + (Y - y) ** 2
            w = s * 6.0 * np.exp(-r2 / 0.006)
            f.u += -(Y - y) * w
            f.v += (X - x) * w
            f.dye[d] = np.maximum(f.dye[d], np.exp(-r2 / 0.004) * 0.95)
    elif name == "taylor_green":
        f.u = 0.4 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
        f.v = -0.4 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        f.dye[0] = (np.abs(X - 0.5) < 0.04) * 0.9
        f.dye[1] = (np.abs(Y - 0.5) < 0.04) * 0.9
        f.dye[2] = ((X - 0.25) ** 2 + (Y - 0.25) ** 2 < 0.004) * 0.9
    if name != "still":
        f.u, f.v = g.project(f.u, f.v)


def tank_set(nu=None, kappa=None, scheme=None, confinement=None, buoyancy=None):
    f = _T["f"]
    if nu is not None:
        f.nu = float(nu)
    if kappa is not None:
        f.kappa = float(kappa)
    if scheme is not None:
        f.scheme = scheme
    if confinement is not None:
        f.confinement = float(confinement)
    if buoyancy is not None:
        f.buoyancy = float(buoyancy)
    return {"ok": True}


def tank_step(steps=1, dt=0.01, splats=(), view="dye", fade=0.0):
    """Apply the stirring the page collected since the last frame, then advance."""
    f = _T["f"]
    t0 = time.perf_counter()
    for s in splats:
        f.splat(float(s["x"]), float(s["y"]), float(s.get("fx", 0)), float(s.get("fy", 0)),
                radius=float(s.get("r", 0.03)), dye=s.get("dye"), amount=float(s.get("amount", 0.8)))
    for _ in range(int(steps)):
        f.step(float(dt))
    if fade:
        f.dye *= 1 - float(fade)
    ms = (time.perf_counter() - t0) * 1000
    out = tank_frame(view)
    out["ms"] = ms
    return out


def tank_frame(view="dye"):
    f = _T["f"]
    g = f.grid
    n = f.n
    out = {"n": n, "view": view, "time": f.time, "energy": g.energy(f.u, f.v),
           "div": float(np.abs(g.divergence(f.u, f.v)).max()),
           "speed": float(np.max(np.hypot(f.u, f.v)))}
    if view == "dye":
        img = np.clip(f.dye[:3], 0, 1).transpose(1, 2, 0) * 255  # (n, n, 3)
        out["img"] = _b64(img[::-1])  # row 0 at the top of the picture
        out["channels"] = 3
    else:
        if view == "vorticity":
            w = g.vorticity(f.u, f.v)
            # a slowly adapting scale, so the colours don't flicker frame to frame
            peak = max(float(np.percentile(np.abs(w), 99.5)), 1e-6)
            _T["wscale"] = 0.9 * _T["wscale"] + 0.1 * peak
            img = _signed(w, _T["wscale"])
        else:  # speed
            sp = np.hypot(f.u, f.v)
            img = np.clip(255 * sp / max(sp.max(), 1e-9), 0, 255)
        out["img"] = _b64(img[::-1])
        out["channels"] = 1
    return out


# ====================================================================== wind tunnel (lattice Boltzmann)


def _shape(name, nx, ny, d):
    cx, cy = ny * 0.9, ny / 2 + 0.5
    y, x = np.mgrid[0:ny, 0:nx]
    if name == "cylinder":
        return (x - cx) ** 2 + (y - cy) ** 2 <= (d / 2) ** 2
    if name == "plate":  # a flat plate across the stream
        return (np.abs(x - cx) <= 1) & (np.abs(y - cy) <= d / 2)
    if name == "square":
        return (np.abs(x - cx) <= d / 2) & (np.abs(y - cy) <= d / 2)
    if name == "airfoil":  # NACA 0012 at 12° incidence, chord 3d
        c = 3 * d
        a = np.radians(-12)
        xr = (x - (cx - c / 3)) * np.cos(a) - (y - cy) * np.sin(a)
        yr = (x - (cx - c / 3)) * np.sin(a) + (y - cy) * np.cos(a)
        t = np.clip(xr / c, 0, 1)
        half = 5 * 0.12 * c * (0.2969 * np.sqrt(t) - 0.126 * t - 0.3516 * t**2 + 0.2843 * t**3 - 0.1015 * t**4)
        return (xr >= 0) & (xr <= c) & (np.abs(yr) <= half)
    return np.zeros((ny, nx), bool)


def tunnel_new(nx=256, ny=96, re=100.0, shape="cylinder", u=0.1, diameter=16):
    d = int(diameter)
    nu = u * d / float(re)
    solid = _shape(shape, nx, ny, d)
    lat = lbm.Lattice(nx, ny, lbm.tau_for(nu), solid=solid, inlet=u, u0=(u, 0.0))
    yy, xx = np.mgrid[0:ny, 0:nx]
    kick = 0.05 * u * np.exp(-((xx - ny * 0.9 - d) ** 2 + (yy - ny / 2) ** 2) / d**2)
    rho, ux, uy = lat.macroscopic()
    lat.f = np.where(solid[None], lat.f, lbm.equilibrium(rho, ux, uy + kick))
    _W.clear()
    _W.update(lat=lat, u=u, d=d, re=float(re), shape=shape, smoke=np.zeros((ny, nx)), probe=[], wscale=u / d * 2,
              X=xx.astype(float), Y=yy.astype(float))
    return {"nx": nx, "ny": ny, "tau": lat.tau, "re": float(re), "d": d, "u": u, "mach": u * np.sqrt(3)}


def tunnel_paint(cells, solid=True, radius=2.0):
    """Add or remove obstacle nodes in discs around the given lattice points (x, y)."""
    lat = _W["lat"]
    m = lat.solid.copy()
    for x, y in cells:
        disk = (_W["X"] - x) ** 2 + (_W["Y"] - y) ** 2 <= radius * radius
        m = m | disk if solid else m & ~disk
    m[:, :2] = False  # keep the inlet clear
    lat.set_solid(m)
    _W["probe"] = []
    return {"solid": int(m.sum())}


def tunnel_set_re(re):
    lat = _W["lat"]
    lat.tau = lbm.tau_for(_W["u"] * _W["d"] / float(re))
    _W["re"] = float(re)
    _W["probe"] = []
    return {"tau": lat.tau}


def _carry_smoke(lat, k):
    """Move the smoke with the flow over k steps (semi-Lagrangian, bilinear), then top up the rake at the inlet."""
    s = _W["smoke"]
    ny, nx = s.shape
    ux, uy = lat.velocity()
    x = np.clip(_W["X"] - k * ux, 0, nx - 1.001)
    y = (_W["Y"] - k * uy) % ny  # the tunnel is periodic across the stream, so the smoke wraps too
    i, j = x.astype(int), np.floor(y).astype(int) % ny
    tx, ty = x - i, y - np.floor(y)
    j1 = (j + 1) % ny
    s = ((s[j, i] * (1 - tx) + s[j, i + 1] * tx) * (1 - ty) + (s[j1, i] * (1 - tx) + s[j1, i + 1] * tx) * ty)
    s *= 0.998
    rake = (np.arange(ny) % 8) < 2
    s[rake, :3] = 1.0
    s[lat.solid] = 0
    _W["smoke"] = s


def tunnel_step(steps=8, view="vorticity"):
    lat = _W["lat"]
    t0 = time.perf_counter()
    d = _W["d"]
    px, py = int(lat.ny * 0.9 + 4 * d), lat.ny // 2
    probe = _W["probe"]
    chunk = 4
    done = 0
    while done < steps:
        k = min(chunk, steps - done)
        for _ in range(k):
            lat.step()
            col = lat.f[:, py, px]
            probe.append(float(col @ lbm.CY / col.sum()))
        _carry_smoke(lat, k)
        done += k
    if not np.isfinite(lat.f).all():
        return {"blown": True}
    del probe[:-6000]
    ms = (time.perf_counter() - t0) * 1000
    ux, uy = lat.velocity()
    out = {"time": lat.time, "ms": ms, "nx": lat.nx, "ny": lat.ny, "re": _W["re"], "tau": lat.tau,
           "st": _strouhal(probe, d, _W["u"]), "probe": [p / _W["u"] for p in probe[-600::3]],
           "max_speed": float(np.max(np.hypot(ux, uy)) / _W["u"])}
    if view == "speed":
        img = np.clip(255 * np.hypot(ux, uy) / (2 * _W["u"]), 0, 255)
    else:
        w = 0.5 * (np.roll(uy, -1, 1) - np.roll(uy, 1, 1)) - 0.5 * (np.roll(ux, -1, 0) - np.roll(ux, 1, 0))
        w[:, :2] = w[:, -2:] = 0  # x is not periodic: the wrapped differences at the inlet and outlet mean nothing
        img = _signed(w, _W["wscale"])
    out["field"] = _b64(img[::-1])
    out["smoke"] = _b64(np.clip(_W["smoke"] * 255, 0, 255)[::-1])
    out["solid"] = _b64((lat.solid * 255)[::-1])
    return out


def _strouhal(probe, d, u):
    """Shedding frequency from the last few upward zero crossings of the probe, once they repeat steadily."""
    s = np.asarray(probe[-4000:])
    if len(s) < 800 or np.ptp(s) < 0.02 * u:
        return None
    s = s - s.mean()
    z = np.flatnonzero((s[:-1] < 0) & (s[1:] >= 0))
    if len(z) < 4:
        return None
    tz = z + (-s[z]) / (s[z + 1] - s[z])
    p = np.diff(tz)[-4:]
    if np.std(p) > 0.05 * np.mean(p):
        return None
    return float(d / (np.mean(p) * u))


def dispatch(fn: str, args: str):
    kw = json.loads(args) if args else {}
    return json.dumps(globals()[fn](**kw), allow_nan=False)
