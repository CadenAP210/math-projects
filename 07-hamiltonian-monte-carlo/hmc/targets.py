"""Distributions to sample, each given by its potential energy U(q) = −log π(q) + const and ∇U.

A sampler only ever asks for U and its gradient at a point, so each target is a function returning the pair.
Targets with a known answer carry an exact sampler too, so the tests and the page can check the chains.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Target:
    name: str
    dim: int
    potential_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]
    exact: Callable[[int, np.random.Generator], np.ndarray] | None = None  # independent draws, when known
    labels: list[str] = field(default_factory=list)
    initial: np.ndarray | None = None  # a sensible starting point; the samplers default to this

    def potential(self, q: np.ndarray) -> float:
        return self.potential_and_grad(q)[0]

    def __post_init__(self):
        if not self.labels:
            self.labels = [f"q{i + 1}" for i in range(self.dim)]


def gaussian(cov: np.ndarray, mean: np.ndarray | None = None, name: str = "Gaussian") -> Target:
    cov = np.asarray(cov, float)
    d = cov.shape[0]
    mean = np.zeros(d) if mean is None else np.asarray(mean, float)
    prec = np.linalg.inv(cov)
    chol = np.linalg.cholesky(cov)

    def pg(q):
        r = q - mean
        g = prec @ r
        return 0.5 * float(r @ g), g

    return Target(name, d, pg, lambda n, rng: mean + rng.standard_normal((n, d)) @ chol.T)


def correlated_2d(rho: float = 0.95) -> Target:
    """Unit variances, correlation ρ: a long thin ridge at 45°, where random-walk proposals are wasted."""
    return gaussian(np.array([[1.0, rho], [rho, 1.0]]), name=f"Gaussian, ρ = {rho}")


def scaled_gaussian(d: int = 100) -> Target:
    """Neal's (2011, §5.3.3.4) test: independent coordinates with standard deviations 0.01, 0.02, …, 1.
    The narrowest direction sets the step size and the widest sets how far a sampler has to travel."""
    sd = np.linspace(0.01, 1.0, d)
    inv_var = 1 / sd**2

    def pg(q):
        g = inv_var * q
        return 0.5 * float(q @ g), g

    return Target(f"{d}-dimensional Gaussian", d, pg, lambda n, rng: rng.standard_normal((n, d)) * sd)


def banana(s: float = 2.0, b: float = 0.25) -> Target:
    """x ~ N(0, s²), y | x ~ N(b(x² − s²), 1): a curved ridge (a twisted Gaussian, after Haario et al.)."""

    @np.errstate(over="ignore", invalid="ignore")
    def pg(q):
        x, y = q
        r = y - b * (x * x - s * s)
        return 0.5 * x * x / s**2 + 0.5 * r * r, np.array([x / s**2 - 2 * b * x * r, r])

    def exact(n, rng):
        x = s * rng.standard_normal(n)
        return np.column_stack([x, b * (x * x - s * s) + rng.standard_normal(n)])

    return Target("Banana", 2, pg, exact, ["x", "y"], np.array([0.0, -b * s * s]))


def funnel(d: int = 10, scale: float = 3.0) -> Target:
    """Neal's funnel (2003): v ~ N(0, 3²), and each of the other d − 1 coordinates ~ N(0, eᵛ).

    The width of the funnel changes by e^{v/2}: at v = −6 the neck is 0.05 wide, at v = 6 the mouth is 20.
    A single step size can't suit both, which is the documented failure. Coordinates are (v, x₁, …)."""
    k = d - 1

    def pg(q):
        v, x = q[0], q[1:]
        ss = float(x @ x)
        e = np.exp(-v)
        U = v * v / (2 * scale**2) + 0.5 * ss * e + 0.5 * k * v
        g = np.empty(d)
        g[0] = v / scale**2 - 0.5 * ss * e + 0.5 * k
        g[1:] = x * e
        return U, g

    def exact(n, rng):
        v = scale * rng.standard_normal(n)
        return np.column_stack([v, rng.standard_normal((n, k)) * np.exp(v / 2)[:, None]])

    labels = ["v"] + [f"x{i + 1}" for i in range(k)]
    return Target(f"Neal's funnel, {d} dimensions", d, pg, exact, labels, np.zeros(d))


def funnel_noncentered(d: int = 10, scale: float = 3.0) -> Target:
    """The same model written as v = 3·ṽ and xᵢ = e^{v/2}·zᵢ with ṽ, zᵢ standard normal. The sampler sees
    an isotropic Gaussian; `funnel_from_noncentered` maps its draws back to (v, x)."""
    t = gaussian(np.eye(d), name=f"Neal's funnel, non-centred, {d} dimensions")
    t.labels = ["ṽ"] + [f"z{i + 1}" for i in range(d - 1)]
    return t


def funnel_from_noncentered(draws: np.ndarray, scale: float = 3.0) -> np.ndarray:
    v = scale * draws[..., :1]
    return np.concatenate([v, draws[..., 1:] * np.exp(v / 2)], axis=-1)


def logistic_regression(X: np.ndarray, y: np.ndarray, prior_sd: np.ndarray, labels: list[str] | None = None,
                        gradient: str = "autodiff", name: str = "Logistic regression") -> Target:
    """Posterior of β for P(y = 1 | x) = σ(xᵀβ) with independent N(0, prior_sd²) priors.

    U(β) = Σᵢ [softplus(ηᵢ) − yᵢηᵢ] + Σⱼ βⱼ² / (2σⱼ²), η = Xβ. With gradient="autodiff" ∇U comes from the
    reverse-mode engine of project 01; with "numpy" from the hand-derived Xᵀ(σ(η) − y) + β/σ². The tests
    check that the two agree."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    inv_var = 1 / np.asarray(prior_sd, float) ** 2

    def pg_numpy(beta):
        eta = X @ beta
        sp = np.logaddexp(0.0, eta)
        U = float(np.sum(sp - y * eta) + 0.5 * beta @ (inv_var * beta))
        g = X.T @ (_sigmoid(eta) - y) + inv_var * beta
        return U, g

    if gradient == "numpy":
        pg = pg_numpy
    elif gradient == "autodiff":
        Tensor, grad = _autodiff()
        # The engine's matmul takes 2-D operands, so β, y and the prior precisions are columns.
        Xt, yt, iv = Tensor(X), Tensor(y[:, None]), Tensor(inv_var[:, None])

        def pg(beta):
            b = Tensor(np.asarray(beta, float)[:, None], requires_grad=True)
            eta = Xt @ b
            # softplus(η) = max(η, 0) + log(1 + e^{−|η|}), stable for any η, from the engine's own ops
            absolute = eta.relu() + (-eta).relu()
            softplus = eta.relu() + ((-absolute).exp() + 1.0).log()
            U = (softplus - yt * eta).sum() + 0.5 * (iv * b * b).sum()
            (g,) = grad(U, [b])
            return float(U.data), g.data[:, 0]
    else:
        raise ValueError(f"unknown gradient {gradient!r}")

    d = X.shape[1]
    return Target(name, d, pg, None, labels or [], np.zeros(d))


def _sigmoid(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1 + e)
    return out


def _autodiff():
    try:
        from autodiff import Tensor, grad
    except ImportError:  # running from this project's folder, next to project 01
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01-autodiff-engine"))
        from autodiff import Tensor, grad
    return Tensor, grad
