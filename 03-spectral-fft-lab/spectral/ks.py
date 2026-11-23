"""The Kuramoto–Sivashinsky equation, u_t = −u u_x − u_xx − u_xxxx, on a periodic domain [0, L).

In Fourier space each mode obeys û_t = (k² − k⁴) û − (ik/2) F[u²]. The linear part is diagonal and stiff:
k⁴ reaches 256 at N = 128, L = 32π. Explicit RK4 would need a time step below 3/256. Two remedies:

Integrating factor (Lawson) RK4. Substitute v = e^{−Lt} û. Then v_t = e^{−Lt} N(e^{Lt} v) has no stiff
linear term, and classical RK4 applies to it. Written back in terms of û, with E = e^{Lh} and E₂ = e^{Lh/2},
so that no e^{−Lh} (which overflows) ever appears:

    a = N(û)
    b = N(E₂ (û + h a/2))
    c = N(E₂ û + h b/2)
    d = N(E û + h E₂ c)
    û ← E û + h/6 (E a + 2E₂ b + 2E₂ c + d)

Exponential time differencing (ETDRK4, Cox–Matthews in Kassam–Trefethen's contour-integral form) is the
standard alternative. Both are fourth order on mildly stiff problems. With |Lh| in the thousands, both show
order reduction (Hochbruck & Ostermann proved it for this ETDRK4): the observed order falls to 2–3.5. ETDRK4
is still 100–500 times more accurate at the same step, because it integrates the linear part of the forcing
exactly. The tests measure all of this.

The product u² is formed on the grid. Modes above 2N/3 are zeroed before and after (the 2/3 rule), so the
quadratic term can't alias back onto the kept modes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .diff import wavenumbers
from .fft import fft, ifft


@dataclass
class KS:
    n: int = 128
    length: float = 32 * np.pi
    dealias: bool = True

    def __post_init__(self):
        self.x = self.length * np.arange(self.n) / self.n
        self.k = wavenumbers(self.n, self.length)
        self.L = self.k**2 - self.k**4
        self.g = -0.5j * self.k
        if self.n % 2 == 0:
            self.g[self.n // 2] = 0  # u_x is an odd derivative: no Nyquist mode
        kmax = np.abs(np.arange(self.n) - self.n * (np.arange(self.n) >= (self.n + 1) // 2)).astype(float)
        self.mask = (kmax <= self.n / 3) if self.dealias else np.ones(self.n, bool)
        self.rev = (-np.arange(self.n)) % self.n

    def real(self, v: np.ndarray) -> np.ndarray:
        """Project onto the coefficients of a real function: v₋ₖ = conj(vₖ).

        The nonlinear term only ever sees the real part of u, so rounding error in the imaginary part evolves
        under the linear operator alone, and its modes with 0 < |k| < 1 grow like e^{t/4}. Without this
        projection that invisible part overflows after a few hundred time units."""
        return 0.5 * (v + np.conj(v[..., self.rev]))

    def nonlinear(self, v: np.ndarray) -> np.ndarray:
        """−(ik/2) F[u²] for spectral coefficients v (any leading batch shape)."""
        u = ifft(v * self.mask).real
        return self.g * fft(u * u) * self.mask

    def ifrk4(self, v: np.ndarray, h: float, steps: int) -> np.ndarray:
        E, E2 = np.exp(self.L * h), np.exp(self.L * h / 2)
        for _ in range(steps):
            a = self.nonlinear(v)
            b = self.nonlinear(E2 * (v + h * a / 2))
            c = self.nonlinear(E2 * v + h * b / 2)
            d = self.nonlinear(E * v + h * E2 * c)
            v = self.real(E * v + h / 6 * (E * a + 2 * E2 * (b + c) + d))
        return v

    def etdrk4_coefficients(self, h: float, m: int = 32):
        """Kassam & Trefethen (2005): evaluate the φ-functions by averaging over a circle in the complex
        plane, which avoids the cancellation in (e^z − 1 − z)/z³ near z = 0."""
        L = self.L * h
        r = np.exp(1j * np.pi * (np.arange(1, m + 1) - 0.5) / m)
        LR = L[:, None] + r[None, :]
        Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=1))
        f1 = h * np.real(np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=1))
        f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=1))
        f3 = h * np.real(np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=1))
        return np.exp(L), np.exp(L / 2), Q, f1, f2, f3

    def etdrk4(self, v: np.ndarray, h: float, steps: int, coef=None) -> np.ndarray:
        E, E2, Q, f1, f2, f3 = coef or self.etdrk4_coefficients(h)
        for _ in range(steps):
            Nv = self.nonlinear(v)
            a = E2 * v + Q * Nv
            Na = self.nonlinear(a)
            b = E2 * v + Q * Na
            Nb = self.nonlinear(b)
            c = E2 * a + Q * (2 * Nb - Nv)
            Nc = self.nonlinear(c)
            v = self.real(E * v + Nv * f1 + 2 * (Na + Nb) * f2 + Nc * f3)
        return v

    def initial(self, kind: str = "kassam", seed: int = 0) -> np.ndarray:
        if kind == "kassam":
            u = np.cos(self.x / 16) * (1 + np.sin(self.x / 16))
        else:
            rng = np.random.default_rng(seed)
            u = 0.1 * rng.standard_normal(self.n)
            u -= u.mean()
        return fft(u)

    def run(self, t_end: float, h: float = 0.25, every: int = 4, scheme: str = "ifrk4", v0=None):
        """Space-time history: rows of u(x) every `every` steps."""
        v = self.initial() if v0 is None else v0
        step = self.ifrk4 if scheme == "ifrk4" else self.etdrk4
        coef = self.etdrk4_coefficients(h) if scheme == "etdrk4" else None
        rows, times = [ifft(v).real], [0.0]
        nsteps = int(round(t_end / h))
        for i in range(0, nsteps, every):
            k = min(every, nsteps - i)
            v = step(v, h, k) if coef is None else step(v, h, k, coef)
            rows.append(ifft(v).real)
            times.append((i + k) * h)
        return np.array(times), np.array(rows), v

    def spectrum(self, v: np.ndarray) -> np.ndarray:
        """|û_k|² / N² for k = 0 … N/2, averaged over any leading axes."""
        p = np.abs(v) ** 2 / self.n**2
        p = p.reshape(-1, self.n).mean(0)
        return p[: self.n // 2 + 1]


def lyapunov(ks: KS, t_end: float = 2000.0, h: float = 0.25, renorm: float = 2.0, transient: float = 200.0,
             eps: float = 1e-7, seed: int = 1):
    """Largest Lyapunov exponent by following a nearby trajectory and renormalising its separation."""
    v = ks.initial("random", seed)
    v = ks.etdrk4(v, h, int(transient / h))
    rng = np.random.default_rng(seed + 1)
    d = rng.standard_normal(ks.n)
    d -= d.mean()
    w = v + fft(eps * d / np.linalg.norm(d))
    coef = ks.etdrk4_coefficients(h)
    k = int(round(renorm / h))
    total, logs = 0.0, []
    for _ in range(int(t_end / renorm)):
        v = ks.etdrk4(v, h, k, coef)
        w = ks.etdrk4(w, h, k, coef)
        diff = ifft(w - v).real
        dist = np.linalg.norm(diff)
        total += np.log(dist / eps)
        logs.append(total)
        w = v + fft(diff * (eps / dist))
    t = renorm * np.arange(1, len(logs) + 1)
    return total / t[-1], t, np.array(logs)
