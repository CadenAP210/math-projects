"""Warmup: tuning the step size and the mass matrix while the chain finds the typical set.

Step size, by dual averaging (Hoffman and Gelman 2014, §3.2; after Nesterov). The quantity driven to zero
is (target acceptance − observed acceptance). The iterate log ε_t = μ − (√t/γ)·h̄_t, where h̄_t is the running
mean of that error, explores aggressively early on. A weighted average of the iterates with weights
t^{−κ} settles, and becomes the step size used for sampling.

Mass matrix, by Stan's windowed scheme. A fast first stretch only tunes ε, while the chain is still far from
the typical set. A series of doubling windows then estimates each coordinate's variance; M⁻¹ is set to that
estimate, shrunk a little towards 10⁻³, and the step size search restarts. A final stretch tunes ε for the
final M.
"""

from __future__ import annotations

import math

import numpy as np


class DualAveraging:
    def __init__(self, step_size: float, target: float = 0.8, gamma: float = 0.05, t0: float = 10.0,
                 kappa: float = 0.75):
        self.target, self.gamma, self.t0, self.kappa = target, gamma, t0, kappa
        self.restart(step_size)

    def restart(self, step_size: float) -> None:
        self.mu = math.log(10 * step_size)  # bias towards larger steps than the current one
        self.t = 0
        self.h_bar = 0.0
        self.log_eps_bar = 0.0
        self.log_eps = math.log(step_size)

    def update(self, accept_prob: float) -> float:
        """Feed one iteration's acceptance statistic; returns the step size for the next iteration."""
        self.t += 1
        eta = 1 / (self.t + self.t0)
        self.h_bar = (1 - eta) * self.h_bar + eta * (self.target - accept_prob)
        self.log_eps = self.mu - math.sqrt(self.t) / self.gamma * self.h_bar
        w = self.t ** -self.kappa
        self.log_eps_bar = w * self.log_eps + (1 - w) * self.log_eps_bar
        return math.exp(self.log_eps)

    @property
    def final(self) -> float:
        return math.exp(self.log_eps_bar)


def windows(n_warmup: int, init_buffer: int = 75, term_buffer: int = 50, base: int = 25) -> list[int]:
    """Iterations (0-based, exclusive ends) at which a mass-matrix window closes, as in Stan. Short warmups
    shrink the buffers to 15% and 10% and use the rest as one window."""
    if n_warmup < 20:
        return []
    if init_buffer + term_buffer + base > n_warmup:
        init_buffer = int(0.15 * n_warmup)
        term_buffer = int(0.1 * n_warmup)
        base = n_warmup - init_buffer - term_buffer
    ends = []
    start, size = init_buffer, base
    last = n_warmup - term_buffer
    while start < last:
        end = start + size
        if end + 2 * size > last:  # the next window wouldn't fit; stretch this one to the end
            end = last
        ends.append(end)
        start, size = end, 2 * size
    return ends


class VarianceWindow:
    """Running mean and variance (Welford) of the draws in the current window."""

    def __init__(self, dim: int):
        self.dim = dim
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = np.zeros(self.dim)
        self.m2 = np.zeros(self.dim)

    def add(self, q: np.ndarray) -> None:
        self.n += 1
        delta = q - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (q - self.mean)

    def inv_mass(self) -> np.ndarray:
        var = self.m2 / max(self.n - 1, 1)
        n = self.n
        return (n / (n + 5.0)) * var + 1e-3 * (5.0 / (n + 5.0))  # Stan's regularisation


def initial_step_size(q, U, g, potential_and_grad, inv_mass, rng, eps: float = 1.0) -> float:
    """Hoffman and Gelman's heuristic (Algorithm 4): halve or double ε until one leapfrog step's acceptance
    probability crosses ½."""
    from .integrators import kinetic, leapfrog

    p = rng.standard_normal(len(q)) / np.sqrt(inv_mass)
    H0 = U + kinetic(p, inv_mass)

    def log_ratio(e):
        _, p1, U1, _ = leapfrog(q, p, g, e, 1, potential_and_grad, inv_mass)
        H1 = U1 + kinetic(p1, inv_mass)
        return H0 - H1 if np.isfinite(H1) else -np.inf

    direction = 1 if log_ratio(eps) > math.log(0.5) else -1
    for _ in range(100):
        r = log_ratio(eps)
        if (direction == 1 and not r > math.log(0.5)) or (direction == -1 and not r < math.log(0.5)):
            break
        eps = eps * 2.0 if direction == 1 else eps / 2.0
    return eps
