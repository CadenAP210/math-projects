import random

from codes import gf256


def test_tables_agree_with_shift_and_add_for_every_pair():
    for a in range(256):
        for b in range(256):
            assert gf256.mul(a, b) == gf256.mul_slow(a, b)


def test_alpha_generates_the_multiplicative_group():
    assert len(set(gf256.EXP[:255])) == 255
    assert 0 not in gf256.EXP[:255]


def test_field_axioms():
    rng = random.Random(0)
    for _ in range(2000):
        a, b, c = (rng.randrange(256) for _ in range(3))
        assert gf256.mul(a, gf256.add(b, c)) == gf256.add(gf256.mul(a, b), gf256.mul(a, c))
        if a:
            assert gf256.mul(a, gf256.inv(a)) == 1
            assert gf256.div(gf256.mul(b, a), a) == b


def test_polynomial_division_inverts_multiplication():
    rng = random.Random(1)
    for _ in range(200):
        q = [rng.randrange(256) for _ in range(rng.randint(1, 12))]
        d = [rng.randrange(1, 256)] + [rng.randrange(256) for _ in range(rng.randint(0, 8))]
        r = [rng.randrange(256) for _ in range(len(d) - 1)] if len(d) > 1 else []
        product = gf256.poly_add(gf256.poly_mul(q, d), r) if r else gf256.poly_mul(q, d)
        quotient, remainder = gf256.poly_divmod(product, d)
        assert quotient == q
        assert remainder == (r or [])
