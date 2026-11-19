import random

import pytest

from ecc.curve import P256, SECP256K1
from ecc.field import batch_inv, egcd, inv, is_probable_prime, legendre, random_prime, sqrt_mod

P224 = 2**224 - 2**96 + 1  # p − 1 = 2⁹⁶·q: the hardest case for Tonelli–Shanks


def test_egcd_bezout_identity():
    rng = random.Random(1)
    for _ in range(200):
        a, b = rng.getrandbits(300), rng.getrandbits(200) + 1
        g, x, y = egcd(a, b)
        assert a * x + b * y == g
        assert a % g == 0 and b % g == 0


@pytest.mark.parametrize("p", [SECP256K1.p, P256.p, SECP256K1.n, 97])
def test_inverse_matches_builtin(p):
    rng = random.Random(p % 1000)
    for _ in range(100):
        a = rng.randrange(1, p)
        assert inv(a, p) == pow(a, -1, p)
    with pytest.raises(ZeroDivisionError):
        inv(0, p)


def test_batch_inverse():
    rng = random.Random(2)
    p = SECP256K1.p
    values = [rng.randrange(1, p) for _ in range(50)]
    assert batch_inv(values, p) == [pow(v, -1, p) for v in values]


@pytest.mark.parametrize("p", [3, 7, 13, 17, 97, 257, 65537, SECP256K1.p, P256.p, P224])
def test_tonelli_shanks(p):
    rng = random.Random(p % 997)
    for _ in range(60):
        a = rng.randrange(p)
        r = sqrt_mod(a, p)
        if legendre(a, p) == -1:
            assert r is None
        else:
            assert r * r % p == a


def test_quadratic_residues_are_half_the_field():
    p = 1009
    squares = {x * x % p for x in range(1, p)}
    assert len(squares) == (p - 1) // 2
    assert all((legendre(a, p) == 1) == (a in squares) for a in range(1, p))


def test_miller_rabin_against_a_sieve():
    N = 20000
    sieve = [True] * N
    sieve[0] = sieve[1] = False
    for i in range(2, N):
        if sieve[i]:
            sieve[i * i::i] = [False] * len(sieve[i * i::i])
    assert [n for n in range(N) if is_probable_prime(n)] == [n for n in range(N) if sieve[n]]


def test_miller_rabin_rejects_carmichael_numbers_and_accepts_curve_primes():
    for c in (561, 1105, 1729, 2465, 2821, 6601, 8911, 3215031751, 2**64 + 1):
        assert not is_probable_prime(c)
    for prime in (SECP256K1.p, SECP256K1.n, P256.p, P256.n, P224, 2**127 - 1):
        assert is_probable_prime(prime)


def test_random_prime_has_requested_size():
    rng = random.Random(3)
    for bits in (8, 20, 40, 64):
        p = random_prime(bits, rng)
        assert p.bit_length() == bits and is_probable_prime(p)
