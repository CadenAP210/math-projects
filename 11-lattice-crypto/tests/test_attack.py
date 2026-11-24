import numpy as np

from lattice import attack
from lattice.zq import solve_mod


def in_row_lattice(B, v) -> bool:
    x = np.linalg.solve(B.T.astype(float), np.asarray(v, dtype=float))
    return np.allclose(x, np.round(x), atol=1e-6)


def test_qary_basis_spans_the_image_of_A():
    rng = np.random.default_rng(0)
    q, n, m = 257, 5, 12
    A, b, s, e = attack.instance(n, m, q, 3.0, rng)
    B = attack.qary_basis(A, q)
    assert np.allclose(B, np.triu(B))
    assert int(np.prod([int(x) for x in np.diag(B)])) == q ** (m - n)
    for _ in range(5):
        z = rng.integers(0, q, n)
        assert in_row_lattice(B, A @ z % q)
    assert not in_row_lattice(B, b)  # b is near the lattice, not on it


def test_embedding_contains_the_planted_short_vector():
    rng = np.random.default_rng(1)
    q, n, m = 257, 6, 18
    A, b, s, e = attack.instance(n, m, q, 3.0, rng)
    E = attack.embedding_basis(A, b, q, 1)
    assert in_row_lattice(E, np.concatenate([e, [1]]))


def test_attack_recovers_small_secrets():
    rng = np.random.default_rng(2)
    q, sigma = 257, 4.0
    for n in (8, 12, 16):
        m = attack.best_m(n, q, sigma, 3 * n)
        A, b, s, e = attack.instance(n, m, q, sigma, rng)
        r = attack.recover(A, b, q)
        assert r["secret"] is not None
        assert np.array_equal(r["secret"], s)
        assert np.array_equal(r["error"], e)
        assert np.array_equal(solve_mod(A[:n], (b[:n] - e[:n]) % q, q), s)


def test_attack_fails_beyond_the_lll_regime():
    rng = np.random.default_rng(3)
    q, sigma, n = 257, 4.0, 30
    m = attack.best_m(n, q, sigma, 3 * n)
    assert not attack.predicted_success(n, m, q, sigma)
    A, b, s, e = attack.instance(n, m, q, sigma, rng)
    r = attack.recover(A, b, q)
    assert r["secret"] is None or not np.array_equal(r["secret"], s)


def test_predicted_gap_shrinks_with_dimension():
    q, sigma = 257, 4.0
    vals = [attack.gap(n, attack.best_m(n, q, sigma, 3 * n), q, sigma) / 1.0219 ** (attack.best_m(n, q, sigma, 3 * n) + 1)
            for n in (10, 20, 30, 40)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_core_svp_reproduces_kyber_round3_estimates():
    import math

    # Kyber round-3 specification, primal attack: block sizes 406, 623, 873 (core-SVP 2^118, 2^182, 2^255)
    for k, eta, beta in [(2, 3, 406), (3, 2, 623), (4, 2, 873)]:
        r = attack.core_svp(256 * k, 3329, math.sqrt(eta / 2), 256 * k)
        assert r["beta"] == beta


def test_toy_instances_need_less_than_bkz_50():
    # the uniform-secret toy at n = 16 is inside LLL's reach: no block size ≥ 50 is even needed
    m = attack.best_m(16, 257, 4.0, 48)
    assert attack.gap(16, m, 257, 4.0) / 0.4 > 1.0219 ** (m + 1)
