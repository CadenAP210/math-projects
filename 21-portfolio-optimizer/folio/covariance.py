"""Covariance estimators and how wrong they are.

With p assets and T days the sample covariance S has p(p+1)/2 numbers estimated from T·p observations, and
its eigenvalues are spread out: the small ones come out too small and the large ones too big. The minimum
variance portfolio puts its weight exactly along the smallest eigenvectors, so it inherits the worst of the
error. Marchenko–Pastur gives the size of the spread for pure noise: if the true covariance is σ²I and
q = p/T, the sample eigenvalues fill [σ²(1 − √q)², σ²(1 + √q)²].

Ledoit and Wolf (2004) shrink S toward a scaled identity, Σ̂ = δ·mI + (1 − δ)·S with m = tr(S)/p, choosing δ
to minimise the expected Frobenius loss. Their consistent estimate of the optimal δ is

    d² = ‖S − mI‖²,   b̄² = (1/T²) Σ_t ‖x_t x_tᵀ − S‖²,   b² = min(b̄², d²),   δ = b²/d²

(norms scaled by 1/p). Shrinking pulls every eigenvalue toward m and leaves eigenvectors alone. The
constant-correlation target of Ledoit and Wolf (2003) keeps each asset's own variance and replaces every
correlation by the average one, which suits a mix of stocks better than a target that says they are all
uncorrelated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Estimate:
    cov: np.ndarray
    shrinkage: float  # δ, 0 for the sample covariance
    target: str


def sample(X: np.ndarray, ddof: int = 1) -> Estimate:
    X = np.asarray(X, float)
    D = X - X.mean(0)
    return Estimate(D.T @ D / (len(X) - ddof), 0.0, "none")


def ledoit_wolf(X: np.ndarray) -> Estimate:
    """Shrinkage toward m·I. Uses the 1/T sample covariance of the demeaned data, as the paper does."""
    X = np.asarray(X, float)
    T, p = X.shape
    D = X - X.mean(0)
    S = D.T @ D / T
    m = np.trace(S) / p
    d2 = ((S - m * np.eye(p)) ** 2).sum() / p
    # (1/T²) Σ_t ‖x_t x_tᵀ − S‖² without forming T outer products: ‖xxᵀ‖² = ‖x‖⁴, ⟨xxᵀ, S⟩ = xᵀSx.
    sq = (D**2).sum(1)
    b2bar = ((sq**2).sum() - 2 * np.einsum("ti,ij,tj->", D, S, D) + T * (S**2).sum()) / (T**2 * p)
    b2 = min(b2bar, d2)
    delta = b2 / d2 if d2 > 0 else 1.0
    return Estimate(delta * m * np.eye(p) + (1 - delta) * S, float(delta), "identity")


def ledoit_wolf_cc(X: np.ndarray) -> Estimate:
    """Shrinkage toward constant correlation (Ledoit and Wolf, 'Honey, I shrunk the sample covariance
    matrix', 2004). δ = max(0, min(1, (π − ρ)/(γ T))), with π the summed asymptotic variances of the entries
    of √T·S, ρ the summed asymptotic covariances between S and the target, and γ the squared distance between
    them."""
    X = np.asarray(X, float)
    T, p = X.shape
    D = X - X.mean(0)
    S = D.T @ D / T
    s = np.sqrt(np.diag(S))
    corr = S / np.outer(s, s)
    rbar = (corr.sum() - p) / (p * (p - 1))
    F = rbar * np.outer(s, s)
    np.fill_diagonal(F, np.diag(S))
    D2 = D**2
    pi_mat = D2.T @ D2 / T - S**2
    pi = pi_mat.sum()
    # ϑ_ii,ij = (1/T) Σ_t (x_ti² − s_ii)(x_ti x_tj − s_ij) = (1/T) Σ_t x_ti³ x_tj − s_ii s_ij
    theta = ((D**3).T @ D) / T - np.diag(S)[:, None] * S
    ratio = s[None, :] / s[:, None]  # √(s_jj/s_ii) at [i, j]
    off = ratio * theta
    np.fill_diagonal(off, 0)
    # Σ_{i≠j} (r̄/2)(√(s_jj/s_ii) ϑ_ii,ij + √(s_ii/s_jj) ϑ_jj,ij); the two halves are equal after relabelling
    rho = np.diag(pi_mat).sum() + rbar * off.sum()
    gamma = ((F - S) ** 2).sum()
    kappa = (pi - rho) / gamma if gamma > 0 else 0.0
    delta = float(max(0.0, min(1.0, kappa / T)))
    return Estimate(delta * F + (1 - delta) * S, delta, "constant correlation")


def ledoit_wolf_corr(X: np.ndarray) -> Estimate:
    """Ledoit–Wolf on standardised returns, then scaled back: shrinks the correlation matrix toward the
    identity and keeps each asset's own variance. Unlike the plain version it doesn't care that a 1-3 year
    Treasury fund moves fifty times less than oil."""
    X = np.asarray(X, float)
    D = X - X.mean(0)
    sd = np.sqrt((D**2).mean(0))
    e = ledoit_wolf(D / sd)
    return Estimate(e.cov * np.outer(sd, sd), e.shrinkage, "identity correlation")


def ewma(X: np.ndarray, lam: float = 0.94) -> Estimate:
    """RiskMetrics exponentially weighted covariance (zero mean), weights ∝ λ^age, normalised to sum to 1."""
    X = np.asarray(X, float)
    T = len(X)
    w = lam ** np.arange(T - 1, -1, -1)
    w /= w.sum()
    return Estimate((X * w[:, None]).T @ X, 0.0, "ewma")


ESTIMATORS = {"sample": sample, "ledoit_wolf": ledoit_wolf, "ledoit_wolf_corr": ledoit_wolf_corr, "ledoit_wolf_cc": ledoit_wolf_cc}


def mp_edges(q: float, sigma2: float = 1.0) -> tuple[float, float]:
    return sigma2 * (1 - np.sqrt(q)) ** 2, sigma2 * (1 + np.sqrt(q)) ** 2


def mp_density(x, q: float, sigma2: float = 1.0):
    """Marchenko–Pastur density for q = p/T ≤ 1."""
    a, b = mp_edges(q, sigma2)
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    inside = (x > a) & (x < b)
    out[inside] = np.sqrt((b - x[inside]) * (x[inside] - a)) / (2 * np.pi * sigma2 * q * x[inside])
    return out


def correlation(C: np.ndarray) -> np.ndarray:
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)
