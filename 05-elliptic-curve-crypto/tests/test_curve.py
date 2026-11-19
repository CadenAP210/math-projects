import itertools
import random

import pytest

from ecc.curve import (P256, SECP256K1, Curve, InvalidPoint, add, decode_point, encode_point, from_jac,
                       jadd, jdouble, ladder, mul, mul_affine, neg, on_curve, points, to_jac)

# y² = x³ + 2x + 3 over GF(97): small enough to check every axiom on every point.
TINY = Curve("tiny", 97, 2, 3, G=(3, 6), n=5)


def test_brute_force_group_axioms():
    pts = points(TINY)
    assert all(on_curve(TINY, P) for P in pts)
    assert abs(len(pts) - (TINY.p + 1)) <= 2 * TINY.p ** 0.5  # Hasse's theorem
    S = set(pts)
    for P in pts:
        assert add(TINY, P, None) == P  # identity
        assert add(TINY, P, neg(TINY, P)) is None  # inverses
        for Q in pts:
            R = add(TINY, P, Q)
            assert R in S  # closure
            assert R == add(TINY, Q, P)  # commutativity


def test_brute_force_associativity():
    pts = points(TINY)
    for P, Q, R in itertools.product(pts, repeat=3):
        assert add(TINY, add(TINY, P, Q), R) == add(TINY, P, add(TINY, Q, R))


def test_point_orders_divide_the_group_order():
    pts = points(TINY)
    N = len(pts)
    for P in pts:
        assert mul_affine(TINY, N, P) is None


@pytest.mark.parametrize("C", [SECP256K1, P256])
def test_standard_curves_are_consistent(C):
    assert on_curve(C, C.G)
    assert mul(C, C.n, C.G) is None
    assert mul(C, C.n - 1, C.G) == neg(C, C.G)


# Published multiples of the secp256k1 generator (x-coordinates).
K1_MULTIPLES = {
    2: 0xC6047F9441ED7D6D3045406E95C07CD85C778E4B8CEF3CA7ABAC09B95C709EE5,
    3: 0xF9308A019258C31049344F85F89D5229B531C845836F99B08601F113BCE036F9,
    4: 0xE493DBF1C10D80F3581E4904930B1404CC6C13900EE0758474FA94ABE8C4CD13,
    5: 0x2F8BDE4D1A07209355B4A7250A5C5128E88B84BDDC619AB7CBA8D569B240EFE4,
}


@pytest.mark.parametrize("k,x", K1_MULTIPLES.items())
def test_secp256k1_published_multiples(k, x):
    assert mul(SECP256K1, k, SECP256K1.G)[0] == x


def test_p256_rfc6979_public_key():
    d = 0xC9AFA9D845BA75166B5C215767B1D6934E50C3DB36E89B127B8A622B120F6721
    assert mul(P256, d, P256.G) == (0x60FED4BA255A9D31C961EB74C6356D68C049B8923B61FA6CE669622E60F29FB6,
                                    0x7903FE1008B8BC99A41AE9E95628BC64F2F1B20C2D7E9F5177A3C294D4462299)


@pytest.mark.parametrize("C", [SECP256K1, P256, TINY])
def test_three_scalar_multiplications_agree(C):
    rng = random.Random(7)
    for _ in range(25):
        k = rng.randrange(C.n * 3)
        expected = mul_affine(C, k, C.G)
        assert mul(C, k, C.G) == expected
        assert ladder(C, k, C.G) == expected


def test_jacobian_doubling_and_addition_match_affine():
    rng = random.Random(8)
    C = P256
    for _ in range(20):
        P = mul(C, rng.randrange(1, C.n), C.G)
        Q = mul(C, rng.randrange(1, C.n), C.G)
        assert from_jac(C, jadd(C, to_jac(P), to_jac(Q))) == add(C, P, Q)
        assert from_jac(C, jdouble(C, to_jac(P))) == add(C, P, P)
        assert from_jac(C, jadd(C, to_jac(P), to_jac(P))) == add(C, P, P)
        assert jadd(C, to_jac(P), to_jac(neg(C, P))) is None


def test_scalar_multiplication_is_a_homomorphism():
    rng = random.Random(9)
    C = SECP256K1
    a, b = rng.randrange(C.n), rng.randrange(C.n)
    assert add(C, mul(C, a, C.G), mul(C, b, C.G)) == mul(C, a + b, C.G)
    assert mul(C, a, mul(C, b, C.G)) == mul(C, a * b, C.G)


@pytest.mark.parametrize("C", [SECP256K1, P256])
def test_point_encoding_round_trip(C):
    rng = random.Random(10)
    for _ in range(10):
        P = mul(C, rng.randrange(1, C.n), C.G)
        assert decode_point(C, encode_point(C, P, compressed=True)) == P
        assert decode_point(C, encode_point(C, P, compressed=False)) == P


def test_decoding_rejects_points_off_the_curve():
    C = P256
    x, y = C.G
    bad = b"\x04" + x.to_bytes(32, "big") + ((y + 1) % C.p).to_bytes(32, "big")
    with pytest.raises(InvalidPoint):
        decode_point(C, bad)
    with pytest.raises(InvalidPoint):
        decode_point(C, b"\x00")
