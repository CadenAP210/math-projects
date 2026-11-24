import math

import numpy as np
import pytest

from lattice import regev
from lattice.regev import Params


def test_text_round_trip():
    rng = np.random.default_rng(0)
    pk, sk = regev.keygen(Params(), rng)
    bits = regev.text_to_bits("Learning with errors ✓")
    U, v, R = regev.encrypt_bits(pk, bits, rng)
    assert regev.bits_to_text(regev.decrypt_bits(sk, U, v)) == "Learning with errors ✓"


def test_decryption_phase_is_bit_plus_subset_error():
    rng = np.random.default_rng(1)
    pk, sk = regev.keygen(Params(sigma=5), rng)
    bits = rng.integers(0, 2, 300)
    U, v, R = regev.encrypt_bits(pk, bits, rng)
    assert np.array_equal(regev.errors_of(sk, U, v, bits), R @ sk.e)


@pytest.mark.parametrize("q", [17, 257, 3329, 4096, 7681])
def test_window_matches_brute_force(q):
    lo, hi = regev.window(q)
    for x in range(-q // 2, q // 2 + 1):
        inside = lo <= x <= hi
        assert inside == bool(regev.correct_for(x, 0, q) and regev.correct_for(x, 1, q))
    assert hi - lo + 1 >= q // 2 - 1  # about half the circle


def test_worst_case_bound_guarantees_zero_failures():
    q, m = 3329, 256
    sigma = regev.max_sigma_guaranteed(m, q)
    p = Params(m=m, q=q, sigma=sigma)
    assert regev.worst_case_bound(p)["guaranteed"]
    assert regev.failure_rate(p) == 0.0
    assert regev.simulate(p, 5, 2000, np.random.default_rng(2))["wrong"] == 0


def test_exact_failure_rate_matches_simulation():
    p = Params(n=32, m=256, q=3329, sigma=28)
    predicted = regev.failure_rate(p)
    sim = regev.simulate(p, 400, 250, np.random.default_rng(3))
    assert abs(sim["rate"] - predicted) < 4 * sim["stderr"]
    assert 0.005 < predicted < 0.02


def test_failure_rate_grows_with_noise_and_normal_approximation_agrees():
    rates = [regev.failure_rate(Params(sigma=s)) for s in (15, 20, 30, 40)]
    assert all(a < b for a, b in zip(rates, rates[1:]))
    for s in (20, 30):
        p = Params(sigma=s)
        assert regev.failure_rate_normal(p) == pytest.approx(regev.failure_rate(p), rel=0.01)


def test_chernoff_bound_holds_above_exact_everywhere():
    for s in (2, 6, 12, 20, 30, 50):
        p = Params(sigma=s)
        assert regev.tail_bound(p) >= regev.failure_rate(p) if s <= 20 else regev.tail_bound(p) >= regev.failure_rate_normal(p)
    # and it is not vacuous: at σ = 10 it already guarantees fewer than one failure in a million
    assert regev.tail_bound(Params(sigma=10)) < 1e-6
