import hashlib
import random

import pytest

from ecc import ecdsa
from ecc.attacks import bsgs, curve_order, is_weak, pollard_rho, recover_from_reused_nonce, toy_curve
from ecc.curve import SECP256K1, Curve, mul, points
from ecc.field import random_prime


def test_point_counting_matches_brute_force():
    rng = random.Random(11)
    for _ in range(12):
        p = random_prime(rng.choice([9, 10, 11]), rng)
        a, b = rng.randrange(p), rng.randrange(p)
        if (4 * a**3 + 27 * b * b) % p == 0:
            continue
        assert curve_order(p, a, b, rng) == len(points(Curve("t", p, a, b, G=(0, 0), n=0)))


@pytest.mark.parametrize("bits", [14, 20, 28])
def test_toy_curve_has_prime_order(bits):
    C = toy_curve(bits, random.Random(bits))
    assert C.p.bit_length() == bits
    assert mul(C, C.n, C.G) is None and C.G is not None
    assert is_weak(C.p, C.n) is None


def test_weak_curve_detection():
    assert is_weak(101, 101) == "anomalous"
    assert is_weak(23, 3) == "embedding degree 2"  # 23 ≡ −1 (mod 3): supersingular-style


@pytest.mark.parametrize("bits", [16, 22, 28])
def test_bsgs_and_rho_recover_the_key(bits):
    rng = random.Random(100 + bits)
    C = toy_curve(bits, rng)
    for _ in range(3):
        k = rng.randrange(1, C.n)
        Q = mul(C, k, C.G)
        assert bsgs(C, C.G, Q).k == k
        assert pollard_rho(C, C.G, Q, rng).k == k


def test_rho_cost_scales_like_square_root_of_n():
    rng = random.Random(5)
    ratios = []
    for bits in (18, 24, 30):
        C = toy_curve(bits, rng)
        ops = [pollard_rho(C, C.G, mul(C, rng.randrange(1, C.n), C.G), rng).ops for _ in range(8)]
        ratios.append(sum(ops) / len(ops) / C.n ** 0.5)
    # Expected about √(π/2) ≈ 1.25 plus distinguished-point overhead; the point is that it doesn't grow.
    assert all(0.5 < r < 3.5 for r in ratios), ratios


def test_nonce_reuse_gives_away_the_key():
    C = SECP256K1
    d, Q = ecdsa.keypair(C, 0x5EC12E7)
    k = 0xDEADBEEF  # the mistake: one nonce for two messages
    z1, z2 = (hashlib.sha256(m).digest() for m in (b"pay alice 1 BTC", b"pay bob 2 BTC"))
    sig1, sig2 = ecdsa.sign(C, d, z1, k=k), ecdsa.sign(C, d, z2, k=k)
    assert sig1[0] == sig2[0]  # the tell: equal r
    d_found, k_found = recover_from_reused_nonce(C.n, ecdsa.hash_to_int(z1, C.n), sig1,
                                                 ecdsa.hash_to_int(z2, C.n), sig2)
    assert (d_found, k_found) == (d, k)
    forged = ecdsa.sign(C, d_found, hashlib.sha256(b"pay mallory everything").digest())
    assert ecdsa.verify(C, Q, hashlib.sha256(b"pay mallory everything").digest(), forged)


def test_deterministic_nonces_differ_per_message():
    C = SECP256K1
    d, _ = ecdsa.keypair(C, 42)
    sigs = {ecdsa.sign(C, d, hashlib.sha256(m).digest())[0] for m in (b"a", b"b", b"c")}
    assert len(sigs) == 3


def test_separate_walks_sharing_a_step_table_find_the_key_together():
    """What the browser's worker pool does: each worker walks alone and only reports distinguished points."""
    from ecc.attacks import RhoWalk, solve_collision

    rng = random.Random(77)
    C = toy_curve(26, rng)
    k = rng.randrange(1, C.n)
    Q = mul(C, k, C.G)
    walks = [RhoWalk(C, C.G, Q, step_seed=1234, start_seed=s) for s in range(4)]
    table, found = {}, None
    while found is None:
        for w in walks:
            for x, y, a, b in w.run(2000):
                if (x, y) in table and table[(x, y)][1] is not w:
                    found = solve_collision(C.n, *table[(x, y)][0], a, b)
                    break
                table[(x, y)] = ((a, b), w)
            if found is not None:
                break
    assert found == k
