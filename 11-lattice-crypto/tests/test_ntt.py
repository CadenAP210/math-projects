import numpy as np
import pytest

from lattice.ntt import NTT, RingLWE, RingParams, cbd, find_root, schoolbook


@pytest.mark.parametrize("n,q", [(8, 17), (16, 97), (64, 257), (256, 7681), (512, 12289)])
def test_ntt_multiplication_matches_schoolbook(n, q):
    rng = np.random.default_rng(n)
    T = NTT(n, q)
    for _ in range(3):
        a, b = rng.integers(0, q, n), rng.integers(0, q, n)
        assert np.array_equal(T.inverse(T.forward(a)), a)
        assert np.array_equal(T.multiply(a, b), schoolbook(a, b, q))


def test_root_has_exact_order():
    psi = find_root(7681, 512)
    assert pow(psi, 512, 7681) == 1 and pow(psi, 256, 7681) == 7680


def test_negacyclic_wraparound():
    T = NTT(8, 17)
    x7 = np.zeros(8, dtype=np.int64)
    x7[7] = 1
    x1 = np.zeros(8, dtype=np.int64)
    x1[1] = 1
    out = T.multiply(x7, x1)  # x⁸ = −1
    assert out[0] == 16 and out[1:].sum() == 0


def test_transform_is_linear():
    T = NTT(64, 257)
    rng = np.random.default_rng(1)
    a, b = rng.integers(0, 257, 64), rng.integers(0, 257, 64)
    assert np.array_equal(T.forward(a + 3 * b) % 257, (T.forward(a) + 3 * T.forward(b)) % 257)


def test_cbd_variance():
    x = cbd(4, 200_000, np.random.default_rng(2))
    assert x.min() >= -4 and x.max() <= 4
    assert x.var() == pytest.approx(2.0, rel=0.02)


def test_ring_lwe_round_trip():
    rng = np.random.default_rng(3)
    R = RingLWE(RingParams())
    for _ in range(10):
        pk, s = R.keygen(rng)
        m = rng.integers(0, 2, 256)
        assert np.array_equal(R.decrypt(s, R.encrypt(pk, m, rng)), m)
