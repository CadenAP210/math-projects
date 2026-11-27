"""Black–Litterman: start from the returns that make a reference portfolio optimal, then tilt them by views.

Reverse optimisation. A mean–variance investor with risk aversion δ holds w = (δΣ)⁻¹μ, so the returns that
make a benchmark w_b optimal are the "equilibrium" returns π = δΣw_b. With no views, optimising on π gives
back w_b exactly.

Views. k views are written Pμ = q + ε, ε ~ N(0, Ω): a row of P with +1 on one asset and −1 on another says
"the first beats the second by q". The prior is μ ~ N(π, τΣ). Bayes' rule for two Gaussians gives the
posterior mean and covariance

    μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹π + PᵀΩ⁻¹q]
    M    = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹,       Σ_BL = Σ + M.

Ω follows He and Litterman, Ω = diag(P τΣ Pᵀ)/c, where c is a confidence: c = 1 trusts a view as much as the
prior, larger c trusts it more.

The benchmark here is equal weight. Market capitalisations would be the textbook choice, but there is no
meaningful cap weight for a basket that holds SPY and also Apple, which SPY contains.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Posterior:
    pi: np.ndarray
    mu: np.ndarray
    cov: np.ndarray
    weights_prior: np.ndarray
    weights: np.ndarray


def implied_returns(Sigma, w_bench, delta: float) -> np.ndarray:
    return delta * np.asarray(Sigma, float) @ np.asarray(w_bench, float)


def posterior(Sigma, w_bench, P=None, q=None, confidence=None, delta: float = 2.5, tau: float = 0.05) -> Posterior:
    Sigma = np.asarray(Sigma, float)
    n = len(Sigma)
    pi = implied_returns(Sigma, w_bench, delta)
    if P is None or len(P) == 0:
        mu, M = pi.copy(), tau * Sigma
    else:
        P = np.atleast_2d(np.asarray(P, float))
        q = np.asarray(q, float)
        conf = np.ones(len(P)) if confidence is None else np.asarray(confidence, float)
        tS = tau * Sigma
        Omega = np.diag(np.diag(P @ tS @ P.T) / conf)
        # The covariance form needs no inverse of Ω:  μ = π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(q − Pπ)
        K = tS @ P.T @ np.linalg.inv(P @ tS @ P.T + Omega)
        mu = pi + K @ (q - P @ pi)
        M = tS - K @ P @ tS
    cov = Sigma + M
    w = np.linalg.solve(delta * cov, mu)
    w_prior = np.linalg.solve(delta * (Sigma + tau * Sigma), pi)
    return Posterior(pi, mu, cov, w_prior / w_prior.sum(), w / w.sum())
