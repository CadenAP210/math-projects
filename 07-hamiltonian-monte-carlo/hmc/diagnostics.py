"""Convergence diagnostics: autocorrelation, effective sample size and R̂.

Draws from a Markov chain are correlated, so N of them carry less information than N independent draws.
The effective sample size is N / τ with τ = 1 + 2 Σₜ ρₜ, the integrated autocorrelation time. Summing the
noisy tail of ρₜ would swamp the estimate, so Geyer's rule stops at the first pair (ρ₂ₖ + ρ₂ₖ₊₁) that is
negative and forces the pair sums to decrease. R̂ compares the spread between chains with the spread
within them; chains that haven't mixed disagree and R̂ rises above 1.

This follows Vehtari, Gelman, Simpson, Carpenter and Bürkner (2021), the method Stan and ArviZ use: split
each chain in half (so a drifting chain disagrees with itself), and rank-normalise the draws first, so the
diagnostics also work for heavy tails. The tests check the numbers against ArviZ.

Draws are arrays shaped (chains, draws) for one quantity.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np


def autocorrelation(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """ρₜ of one chain, by FFT (zero-padded so the circular correlation doesn't wrap around)."""
    x = np.asarray(x, float)
    n = len(x)
    acov = _autocov(x[None, :])[0]
    rho = acov / acov[0] if acov[0] > 0 else np.zeros(n)
    return rho if max_lag is None else rho[: max_lag + 1]


def _autocov(x: np.ndarray) -> np.ndarray:
    """Biased autocovariance (divided by n) of each row."""
    n = x.shape[1]
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x - x.mean(axis=1, keepdims=True), n=size, axis=1)
    return np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :n] / n


def split_chains(draws: np.ndarray) -> np.ndarray:
    draws = np.atleast_2d(draws)
    half = draws.shape[1] // 2
    # an odd draw count drops the middle draw, as ArviZ does
    return np.concatenate([draws[:, :half], draws[:, -half:]], axis=0)


def _ess_raw(draws: np.ndarray) -> float:
    """Geyer's initial monotone sequence estimator over all chains (no splitting, no ranks)."""
    m, n = draws.shape
    if n < 4 or np.ptp(draws) == 0:
        return float("nan")
    acov = _autocov(draws)
    chain_mean = draws.mean(axis=1)
    mean_var = acov[:, 0].mean() * n / (n - 1)
    var_plus = mean_var * (n - 1) / n
    if m > 1:
        var_plus += np.var(chain_mean, ddof=1)
    rho = np.zeros(n)
    rho[0] = even = 1.0
    rho[1] = odd = 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    t = 1
    while t < n - 3 and even + odd > 0:
        even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if even + odd >= 0:
            rho[t + 1], rho[t + 2] = even, odd
        t += 2
    max_t = t - 2
    if even > 0:  # use the last positive even term too (Vehtari et al. §3.2)
        rho[max_t + 1] = even
    t = 1
    while t <= max_t - 2:  # initial monotone sequence
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = rho[t + 2] = (rho[t - 1] + rho[t]) / 2
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * rho[: max_t + 1].sum() + rho[max_t + 1 : max_t + 2].sum()
    tau = max(tau, 1 / np.log10(total))  # caps the ESS of antithetic chains at N·log10(N)
    return total / tau


def _rhat_raw(draws: np.ndarray) -> float:
    m, n = draws.shape
    if m < 2 or np.ptp(draws) == 0:
        return float("nan")
    between = n * np.var(draws.mean(axis=1), ddof=1)
    within = np.mean(np.var(draws, axis=1, ddof=1))
    return float(np.sqrt(((n - 1) / n * within + between / n) / within))


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1…N over the whole array, ties sharing their average rank (rejected proposals repeat)."""
    flat = x.ravel()
    order = np.argsort(flat, kind="mergesort")
    sorted_vals = flat[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_vals)) + 1]
    ends = np.r_[starts[1:], len(flat)]
    avg = (starts + ends + 1) / 2  # average of the 1-based positions starts+1 … ends
    ranks = np.empty(len(flat))
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks.reshape(x.shape)


_inv_cdf = np.vectorize(NormalDist().inv_cdf)


def _z_scale(x: np.ndarray) -> np.ndarray:
    """Blom's normal scores: replace each draw by Φ⁻¹((rank − 3/8) / (N + 1/4))."""
    return _inv_cdf((_ranks(x) - 0.375) / (x.size + 0.25))


def ess(draws: np.ndarray, method: str = "bulk") -> float:
    """Effective sample size. "bulk" is for means and medians (rank-normalised split chains), "tail" for
    the 5% and 95% quantiles, "mean" the classic estimator on the raw split chains."""
    draws = np.atleast_2d(np.asarray(draws, float))
    split = split_chains(draws)
    if method == "mean":
        return _ess_raw(split)
    if method == "bulk":
        return _ess_raw(_z_scale(split))
    if method == "tail":
        q05, q95 = np.quantile(draws, [0.05, 0.95])
        return min(_ess_raw(split_chains((draws <= q05).astype(float))),
                   _ess_raw(split_chains((draws <= q95).astype(float))))
    raise ValueError(method)


def rhat(draws: np.ndarray) -> float:
    """Rank-normalised split R̂: the larger of the R̂ for location and for scale (folded draws)."""
    draws = np.atleast_2d(np.asarray(draws, float))
    split = split_chains(draws)
    folded = split_chains(np.abs(draws - np.median(draws)))
    return max(_rhat_raw(_z_scale(split)), _rhat_raw(_z_scale(folded)))


def summary(draws: np.ndarray, labels: list[str] | None = None) -> list[dict]:
    """Per parameter: mean, sd, 5% and 95% quantiles, bulk and tail ESS, R̂. draws: (chains, n, d)."""
    draws = np.asarray(draws, float)
    if draws.ndim == 2:
        draws = draws[None]
    out = []
    for j in range(draws.shape[2]):
        x = draws[:, :, j]
        q05, q50, q95 = np.quantile(x, [0.05, 0.5, 0.95])
        out.append({"label": labels[j] if labels else f"q{j + 1}", "mean": float(x.mean()), "sd": float(x.std()),
                    "q05": float(q05), "median": float(q50), "q95": float(q95),
                    "ess_bulk": ess(x, "bulk"), "ess_tail": ess(x, "tail"), "rhat": rhat(x)})
    return out
