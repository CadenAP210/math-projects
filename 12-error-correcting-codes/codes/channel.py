"""The binary-input Gaussian channel and its limits.

BPSK sends each bit as ±√Es; the receiver sees that plus Gaussian noise of power N0/2. With a code of
rate R, each information bit costs Es/R, so Eb/N0 = (Es/N0)/R is the fair way to compare codes.

Shannon's theorem caps the rate at the channel capacity C. For any input, C = ½·log₂(1 + 2Es/N0) bits per
real dimension, which gives the famous limit Eb/N0 ≥ (2^(2R) − 1)/(2R): 0 dB at R = ½, and −1.59 dB as
R → 0. Restricting the input to ±1, as BPSK does, costs a little more: C = 1 − E[log₂(1 + e^(−2y/σ²))]
with y ~ N(1, σ²), computed here by Gauss–Hermite quadrature.
"""

from __future__ import annotations

import math

import numpy as np

_NODES, _WEIGHTS = np.polynomial.hermite.hermgauss(80)


def uncoded_ber(ebn0_db: float) -> float:
    """Q(√(2Eb/N0)), the bit error rate of plain BPSK."""
    return 0.5 * math.erfc(math.sqrt(10 ** (ebn0_db / 10)))


def bpsk_capacity(es_n0: float) -> float:
    """Bits per channel use for ±1 inputs on AWGN with Es/N0 given as a ratio (not dB)."""
    sigma = math.sqrt(1 / (2 * es_n0))
    y = 1 + math.sqrt(2) * sigma * _NODES  # E[f(y)] = Σ wᵢ f(1 + √2 σ xᵢ) / √π
    return 1 - float(np.sum(_WEIGHTS * np.logaddexp(0, -2 * y / sigma**2) / math.log(2)) / math.sqrt(math.pi))


def shannon_limit_db(rate: float) -> float:
    """Smallest Eb/N0 at which any code of this rate can be reliable, inputs unconstrained."""
    return 10 * math.log10((2 ** (2 * rate) - 1) / (2 * rate))


def bpsk_limit_db(rate: float) -> float:
    """The same limit when the transmitter may only send ±1."""
    lo, hi = -2.0, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if bpsk_capacity(rate * 10 ** (mid / 10)) >= rate:
            hi = mid
        else:
            lo = mid
    return hi


def bit_flip_probability(ebn0_db: float, rate: float) -> float:
    """Hard-decision crossover probability per coded bit."""
    return 0.5 * math.erfc(math.sqrt(rate * 10 ** (ebn0_db / 10)))
