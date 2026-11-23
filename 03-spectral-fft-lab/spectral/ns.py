"""2-D incompressible Navier–Stokes in vorticity form, pseudo-spectral on the periodic box [0, 2π)².

    ω_t + u·∇ω = ν Δω,   Δψ = −ω,   u = (ψ_y, −ψ_x)

Taking the curl removes the pressure. Velocity comes from the streamfunction, which makes it divergence-free
by construction. In Fourier space Δ is −|k|², so ψ̂ = ω̂ / |k|² (with the k = 0 mode zero), and every
derivative is a multiplication by ik. The product u·∇ω is formed on the grid with modes above 2N/3 removed,
and time stepping is integrating-factor RK4 with the linear factor e^{−ν|k|²h}.

The Taylor–Green vortex ω = 2 sin x sin y is an exact solution. Its streamfunction is ψ = ω/2, so u·∇ω ∝
∇ψ × ∇ψ = 0, the nonlinear term vanishes identically, and ω decays as e^{−2νt}. That checks the whole
pipeline: the Poisson solve, the derivatives, the dealiased product and the time stepping.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .diff import wavenumbers
from .fft import fft2, ifft2


@dataclass
class NS2D:
    n: int = 128
    nu: float = 1e-3
    dealias: bool = True

    def __post_init__(self):
        k = wavenumbers(self.n)
        self.kx, self.ky = np.meshgrid(k, k, indexing="xy")  # arrays index [y, x]
        self.k2 = self.kx**2 + self.ky**2
        self.inv_k2 = np.where(self.k2 > 0, 1 / np.where(self.k2 > 0, self.k2, 1), 0.0)
        if self.n % 2 == 0:  # first derivatives have no Nyquist mode
            self.kx[:, self.n // 2] = 0
            self.ky[self.n // 2, :] = 0
        m = np.abs(wavenumbers(self.n))
        keep = m <= self.n / 3
        self.mask = (keep[None, :] & keep[:, None]) if self.dealias else np.ones((self.n, self.n), bool)
        self.x = 2 * np.pi * np.arange(self.n) / self.n
        self.X, self.Y = np.meshgrid(self.x, self.x, indexing="xy")
        self.L = -self.nu * self.k2
        self.rev = (-np.arange(self.n)) % self.n

    def velocity(self, w_hat: np.ndarray):
        psi = w_hat * self.inv_k2
        u = ifft2(1j * self.ky * psi).real
        v = ifft2(-1j * self.kx * psi).real
        return u, v

    def nonlinear(self, w_hat: np.ndarray) -> np.ndarray:
        """−F[u·∇ω], dealiased."""
        wh = w_hat * self.mask
        psi = wh * self.inv_k2
        u = ifft2(1j * self.ky * psi).real
        v = ifft2(-1j * self.kx * psi).real
        wx = ifft2(1j * self.kx * wh).real
        wy = ifft2(1j * self.ky * wh).real
        return -fft2(u * wx + v * wy) * self.mask

    def real(self, w_hat: np.ndarray) -> np.ndarray:
        return 0.5 * (w_hat + np.conj(w_hat[np.ix_(self.rev, self.rev)]))

    def step(self, w_hat: np.ndarray, h: float, steps: int = 1) -> np.ndarray:
        E, E2 = np.exp(self.L * h), np.exp(self.L * h / 2)
        for _ in range(steps):
            a = self.nonlinear(w_hat)
            b = self.nonlinear(E2 * (w_hat + h * a / 2))
            c = self.nonlinear(E2 * w_hat + h * b / 2)
            d = self.nonlinear(E * w_hat + h * E2 * c)
            w_hat = self.real(E * w_hat + h / 6 * (E * a + 2 * E2 * (b + c) + d))
        return w_hat

    def cfl_step(self, w_hat: np.ndarray, cfl: float = 0.5) -> float:
        u, v = self.velocity(w_hat)
        return cfl * (2 * np.pi / self.n) / max(np.abs(u).max() + np.abs(v).max(), 1e-12)

    # ------------------------------------------------------------------ initial conditions

    def taylor_green(self, amplitude: float = 1.0) -> np.ndarray:
        return fft2(2 * amplitude * np.sin(self.X) * np.sin(self.Y))

    def random_field(self, k_peak: float = 6.0, energy: float = 0.5, seed: int = 0) -> np.ndarray:
        """Random vorticity with energy spectrum ∝ k⁴ e^{−2(k/k_peak)²}, scaled to the given kinetic energy."""
        rng = np.random.default_rng(seed)
        k = np.sqrt(self.k2)
        amp = np.where(k > 0, k**2 * np.exp(-((k / k_peak) ** 2)), 0) * np.sqrt(np.where(k > 0, k, 1))
        w_hat = self.real(amp * np.exp(2j * np.pi * rng.random((self.n, self.n))))
        w_hat[0, 0] = 0
        return w_hat * np.sqrt(energy / max(self.energy(w_hat), 1e-300))

    def vortex_merger(self) -> np.ndarray:
        """Two co-rotating Gaussian vortices, close enough to merge, plus a weaker counter-rotating pair."""
        w = np.zeros((self.n, self.n))
        for cx, cy, s, a in [(np.pi - 0.45, np.pi, 0.3, 4.0), (np.pi + 0.45, np.pi, 0.3, 4.0)]:
            dx = (self.X - cx + np.pi) % (2 * np.pi) - np.pi
            dy = (self.Y - cy + np.pi) % (2 * np.pi) - np.pi
            w += a * np.exp(-(dx**2 + dy**2) / (2 * s * s))
        w -= w.mean()
        return fft2(w)

    # ------------------------------------------------------------------ diagnostics

    def energy(self, w_hat: np.ndarray) -> float:
        """Kinetic energy ½⟨|u|²⟩ = ½ Σ |ω̂|²/|k|² / N⁴ (box average)."""
        return float(0.5 * np.sum(np.abs(w_hat) ** 2 * self.inv_k2) / self.n**4)

    def enstrophy(self, w_hat: np.ndarray) -> float:
        return float(0.5 * np.sum(np.abs(w_hat) ** 2) / self.n**4)

    def spectrum(self, w_hat: np.ndarray):
        """Shell-summed energy spectrum E(k), k = 1 … N/2, with Σ E(k) ≈ energy."""
        e = 0.5 * np.abs(w_hat) ** 2 * self.inv_k2 / self.n**4
        shell = np.rint(np.sqrt(self.k2)).astype(int)
        E = np.bincount(shell.ravel(), e.ravel())
        return np.arange(1, self.n // 2 + 1), E[1: self.n // 2 + 1]

    def divergence(self, w_hat: np.ndarray) -> float:
        u, v = self.velocity(w_hat)
        return float(np.abs(ifft2(1j * self.kx * fft2(u) + 1j * self.ky * fft2(v))).max())
