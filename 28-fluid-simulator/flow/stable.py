"""Stable fluids: incompressible Navier–Stokes on a grid, after Stam (SIGGRAPH 1999, and the FFT version of 2001).

The velocity u on an N × N grid of cell centres over the unit square is advanced by splitting each step into
pieces that are each easy to do exactly or stably:

1. forces:     u += dt f
2. advection:  u(x) ← u(x − dt u(x)), by tracing each cell centre back along the flow and interpolating there.
               The new value is always an average of old ones, so it can never grow: the scheme is stable for any
               time step, at the price of numerical smoothing.
3. diffusion:  û_k ← û_k exp(−ν |k|² dt) in Fourier space, which is the exact solution of the heat equation.
4. projection: û_k ← û_k − k (k · û_k)/|k|², which removes the gradient part (Helmholtz–Hodge) and leaves a field
               whose spectral divergence is zero to round-off.

The periodic domain uses the FFT directly. The box with free-slip walls uses the same FFT on a mirrored copy of the
grid, twice as wide and twice as tall: u is odd across the walls at x = 0, 1 and even across y = 0, 1 (v the other
way round), so the projection on the doubled torus keeps those symmetries and the normal velocity vanishes on the
walls exactly.

Advection can be plain semi-Lagrangian (first order) or MacCormack (Selle et al. 2008): advect forward, advect the
result backward, and correct by half the round-trip error, clamped to the values the forward step interpolated
from, which stays stable and is second order in smooth regions.
"""

from __future__ import annotations

import numpy as np


class Grid:
    """Wavenumbers and helpers for an N × N grid on the unit square, periodic or a mirrored box."""

    def __init__(self, n, box=False):
        self.n = int(n)
        self.box = bool(box)
        self.h = 1.0 / n
        m = 2 * n if box else n
        k = 2 * np.pi * np.fft.fftfreq(m, d=self.h)
        # The Nyquist mode of an even grid has no well-defined derivative (its ±k partners are the same mode);
        # giving it k = 0 keeps every spectral operator real and the projection exactly idempotent.
        k[m // 2] = 0.0
        self.kx, self.ky = np.meshgrid(k, k)  # [row = y, column = x]
        self.k2 = self.kx**2 + self.ky**2
        self.k2_safe = np.where(self.k2 == 0, 1.0, self.k2)
        c = (np.arange(n) + 0.5) * self.h
        self.X, self.Y = np.meshgrid(c, c)

    # ------------------------------------------------------------- mirror images for the box

    def extend(self, a, odd_x, odd_y):
        if not self.box:
            return a
        sx = -1.0 if odd_x else 1.0
        sy = -1.0 if odd_y else 1.0
        top = np.concatenate([a, sx * a[:, ::-1]], axis=1)
        return np.concatenate([top, sy * top[::-1, :]], axis=0)

    def crop(self, a):
        return a[: self.n, : self.n] if self.box else a

    def spectra(self, u, v):
        return np.fft.fft2(self.extend(u, True, False)), np.fft.fft2(self.extend(v, False, True))

    def back(self, U, V):
        return self.crop(np.fft.ifft2(U).real), self.crop(np.fft.ifft2(V).real)

    # ------------------------------------------------------------- the linear steps

    def project(self, u, v):
        """Remove the gradient part. Returns the divergence-free field and the pressure-like potential."""
        U, V = self.spectra(u, v)
        div = self.kx * U + self.ky * V  # (i k · û) / i
        P = div / self.k2_safe
        P[0, 0] = 0
        U = U - self.kx * P
        V = V - self.ky * P
        uu, vv = self.back(U, V)
        return uu, vv

    def diffuse(self, u, v, nu, dt):
        if nu <= 0:
            return u, v
        U, V = self.spectra(u, v)
        decay = np.exp(-nu * self.k2 * dt)
        return self.back(U * decay, V * decay)

    def diffuse_scalar(self, s, kappa, dt):
        if kappa <= 0:
            return s
        S = np.fft.fft2(self.extend(s, False, False))
        return self.crop(np.fft.ifft2(S * np.exp(-kappa * self.k2 * dt)).real)

    def divergence(self, u, v):
        """Spectral divergence, the quantity the projection sets to zero."""
        U, V = self.spectra(u, v)
        return self.crop(np.fft.ifft2(1j * (self.kx * U + self.ky * V)).real)

    def divergence_fd(self, u, v):
        """Central-difference divergence on the interior, as an independent check (it is not exactly zero)."""
        h = self.h
        d = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * h) + (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * h)
        return d

    def vorticity(self, u, v):
        U, V = self.spectra(u, v)
        return self.crop(np.fft.ifft2(1j * (self.kx * V - self.ky * U)).real)

    def energy(self, u, v):
        return 0.5 * float(np.mean(u * u + v * v))

    # ------------------------------------------------------------- advection

    def sample(self, q, x, y, bounds=False):
        """Bilinear interpolation of the cell-centred field q at points (x, y) of the unit square.

        Periodic grids wrap; the box clamps to the outermost cell centres. With bounds=True also returns the
        smallest and largest of the four values used, for the MacCormack limiter.
        """
        n, h = self.n, self.h
        gx = x / h - 0.5
        gy = y / h - 0.5
        if self.box:
            gx = np.clip(gx, 0, n - 1)
            gy = np.clip(gy, 0, n - 1)
            i0 = np.minimum(np.floor(gx).astype(int), n - 2)
            j0 = np.minimum(np.floor(gy).astype(int), n - 2)
            i1, j1 = i0 + 1, j0 + 1
        else:
            fx = np.floor(gx)
            fy = np.floor(gy)
            i0 = fx.astype(int) % n
            j0 = fy.astype(int) % n
            i1 = (i0 + 1) % n
            j1 = (j0 + 1) % n
            gx = gx - fx + i0
            gy = gy - fy + j0
        tx = gx - i0
        ty = gy - j0
        a, b, c, d = q[j0, i0], q[j0, i1], q[j1, i0], q[j1, i1]
        out = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty
        if bounds:
            lo = np.minimum(np.minimum(a, b), np.minimum(c, d))
            hi = np.maximum(np.maximum(a, b), np.maximum(c, d))
            return out, lo, hi
        return out

    def backtrace(self, u, v, dt):
        """Departure points by a midpoint (RK2) step backward along the velocity field."""
        X, Y = self.X, self.Y
        xm = X - 0.5 * dt * u
        ym = Y - 0.5 * dt * v
        um = self.sample(u, xm, ym)
        vm = self.sample(v, xm, ym)
        return X - dt * um, Y - dt * vm

    def advect(self, fields, u, v, dt, scheme="linear"):
        """Carry each field in the list along (u, v) for time dt."""
        xb, yb = self.backtrace(u, v, dt)
        if scheme == "linear":
            return [self.sample(q, xb, yb) for q in fields]
        xf, yf = self.backtrace(-u, -v, dt)  # forward trace, for the reverse advection
        out = []
        for q in fields:
            fwd, lo, hi = self.sample(q, xb, yb, bounds=True)
            rev = self.sample(fwd, xf, yf)
            corrected = fwd + 0.5 * (q - rev)
            # Selle et al.: where the correction leaves the range of the values interpolated from, the step is
            # not trusted and falls back to the plain semi-Lagrangian value
            if scheme == "maccormack_unlimited":
                out.append(corrected)
                continue
            bad = (corrected < lo) | (corrected > hi)
            out.append(np.where(bad, fwd, corrected))
        return out


class Fluid:
    """Velocity and any number of dye fields on a Grid, advanced by the stable-fluids splitting."""

    def __init__(self, n=128, box=True, nu=0.0, kappa=0.0, scheme="linear", dyes=3, confinement=0.0, buoyancy=0.0):
        self.grid = Grid(n, box)
        self.nu, self.kappa, self.scheme = float(nu), float(kappa), scheme
        self.confinement, self.buoyancy = float(confinement), float(buoyancy)
        self.u = np.zeros((n, n))
        self.v = np.zeros((n, n))
        self.dye = np.zeros((dyes, n, n))
        self.time = 0.0

    @property
    def n(self):
        return self.grid.n

    def splat(self, x, y, fx, fy, radius=0.03, dye=None, amount=1.0):
        """Push the fluid with a Gaussian blob of force (an impulse, in velocity units) and optionally drop dye."""
        g = self.grid
        w = np.exp(-((g.X - x) ** 2 + (g.Y - y) ** 2) / (radius * radius))
        self.u += fx * w
        self.v += fy * w
        if dye is not None:
            self.dye[int(dye)] = np.minimum(self.dye[int(dye)] + amount * w, 1.0)

    def _confine(self, dt):
        """Vorticity confinement (Fedkiw, Stam & Jensen 2001): a force that spins up existing vortices,
        replacing some of the rotation the advection smears away."""
        g = self.grid
        w = g.vorticity(self.u, self.v)
        a = np.abs(w)
        gy, gx = np.gradient(a, g.h)
        mag = np.sqrt(gx * gx + gy * gy) + 1e-12
        nx, ny = gx / mag, gy / mag
        eps = self.confinement * g.h
        self.u += dt * eps * ny * w
        self.v -= dt * eps * nx * w

    def step(self, dt):
        g = self.grid
        if self.confinement:
            self._confine(dt)
        if self.buoyancy:
            self.v += dt * self.buoyancy * self.dye.sum(axis=0)
        u, v = self.u, self.v
        moved = g.advect([u, v, *self.dye], u, v, dt, self.scheme)
        u, v = moved[0], moved[1]
        dye = np.array(moved[2:])
        u, v = g.diffuse(u, v, self.nu, dt)
        self.u, self.v = g.project(u, v)
        if self.kappa:
            dye = np.array([g.diffuse_scalar(d, self.kappa, dt) for d in dye])
        self.dye = dye
        self.time += dt

    def cfl(self, dt):
        return float(np.max(np.hypot(self.u, self.v)) * dt / self.grid.h)


def taylor_green(n, u0=1.0, nu=0.0, scheme="linear", box=False):
    """The periodic Taylor–Green vortex u = U sin 2πx cos 2πy, v = −U cos 2πx sin 2πy on the unit square.

    It is a steady solution of the Euler equations (the nonlinear term is a pure gradient), so with viscosity its
    energy decays as exp(−2 ν |k|² t), |k|² = 8π². Any faster decay is the scheme's own numerical viscosity.
    """
    f = Fluid(n, box=box, nu=nu, scheme=scheme, dyes=0)
    X, Y = f.grid.X, f.grid.Y
    f.u = u0 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    f.v = -u0 * np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    return f
