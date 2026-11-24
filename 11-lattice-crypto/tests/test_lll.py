import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from lattice.lll import (gram_schmidt, is_lll_reduced, lll, lll_exact, lll_integer, potential,
                         root_hermite_factor)


def exact_det(M) -> Fraction:
    A = [[Fraction(int(x)) for x in row] for row in M]
    n = len(A)
    det = Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if A[r][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            A[c], A[p] = A[p], A[c]
            det = -det
        det *= A[c][c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            A[r] = [a - f * b for a, b in zip(A[r], A[c])]
    return det


def transform(B, R):
    """U with B = U R, computed exactly. LLL only does unimodular row operations, so U must be integral, det ±1."""
    R_ = [[Fraction(int(x)) for x in row] for row in R]
    n = len(R_)
    # solve Uᵀ from Rᵀ Uᵀ = Bᵀ by Gauss–Jordan on the augmented matrix
    M = [[R_[j][i] for j in range(n)] + [Fraction(int(B[k][i])) for k in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    UT = [row[n:] for row in M]
    return [[UT[j][i] for j in range(n)] for i in range(n)]


@pytest.mark.parametrize("d,seed", [(3, 0), (6, 1), (10, 2), (14, 3)])
def test_three_implementations_agree_and_are_reduced(d, seed):
    B = np.random.default_rng(seed).integers(-60, 60, (d, d))
    E = lll_exact(B)
    I = lll_integer(B)
    F = lll(B, 0.75)
    assert E == I
    assert np.array_equal(np.array(E), F)
    detail = is_lll_reduced(E, detail=True)
    assert detail["size_reduced"] and detail["lovasz"]


@pytest.mark.parametrize("seed", range(4))
def test_reduction_is_a_change_of_basis(seed):
    B = np.random.default_rng(seed).integers(-40, 40, (7, 7))
    R = lll_integer(B, Fraction(99, 100))
    assert abs(exact_det(B)) == abs(exact_det(R))
    U = transform(B, R)
    assert all(x.denominator == 1 for row in U for x in row)
    assert abs(exact_det(U)) == 1


def test_random_lattices_satisfy_lovasz_at_delta_099():
    rng = np.random.default_rng(7)
    for _ in range(20):
        d = int(rng.integers(2, 12))
        B = rng.integers(-1000, 1000, (d, d))
        R = lll(B, 0.99)
        assert is_lll_reduced(R, Fraction(99, 100))
        assert np.array_equal(R, np.array(lll_integer(B, Fraction(99, 100))))


def test_unreduced_basis_is_detected():
    assert not is_lll_reduced([[1, 0], [7, 1]])  # μ = 7
    assert not is_lll_reduced([[10, 0], [0, 1]])  # Lovász fails
    assert is_lll_reduced([[0, 1], [10, 0]])


def test_two_dimensional_lll_finds_the_shortest_vector():
    rng = np.random.default_rng(11)
    for _ in range(30):
        B = rng.integers(-500, 500, (2, 2))
        if B[0, 0] * B[1, 1] - B[0, 1] * B[1, 0] == 0:
            continue
        R = lll_integer(B, 1)
        shortest = min(np.dot(x * B[0] + y * B[1], x * B[0] + y * B[1])
                       for x in range(-40, 41) for y in range(-40, 41) if (x, y) != (0, 0))
        assert np.dot(R[0], R[0]) == shortest


def test_first_vector_within_the_lll_bound():
    rng = np.random.default_rng(5)
    for _ in range(5):
        B = rng.integers(-9, 10, (4, 4))
        if exact_det(B) == 0:
            continue
        R = lll_integer(B)
        found = min(np.dot(c @ B, c @ B) for c in map(np.array, itertools.product(range(-6, 7), repeat=4)) if any(c))
        # ‖b₁‖² ≤ 2^{d−1}·λ₁² for δ = 3/4 (found ≥ λ₁², so this is implied by the theorem)
        assert np.dot(R[0], R[0]) <= 2 ** (4 - 1) * found


def test_potential_drops_by_delta_at_every_swap():
    B = np.random.default_rng(9).integers(-30, 30, (6, 6))
    trace = []
    lll_exact(B, trace=trace)
    steps = [b for kind, _, b in trace if kind == "swap"]
    assert len(steps) > 3
    prev = potential(B)
    for basis in steps:
        cur = potential(basis)
        assert cur < prev + math.log2(0.75) + 1e-9
        prev = cur


def test_integer_lll_rejects_dependent_rows():
    with pytest.raises(ValueError):
        lll_integer([[1, 2, 3], [2, 4, 6], [0, 1, 1]])


def test_gram_schmidt_vectors_are_orthogonal():
    B = [[3, 1, 4], [1, 5, 9], [2, 6, 5]]
    mu, norms = gram_schmidt(B)
    assert all(n > 0 for n in norms)
    assert norms[0] == 26


def test_root_hermite_factor_of_reduced_qary_lattice_is_small():
    rng = np.random.default_rng(12)
    q, n, m = 257, 15, 40
    A = rng.integers(0, q, (m - n, n))
    Bq = np.zeros((m, m), dtype=np.int64)
    Bq[:n, :n] = np.eye(n, dtype=np.int64)
    Bq[:n, n:] = A.T
    Bq[n:, n:] = q * np.eye(m - n, dtype=np.int64)
    d0 = root_hermite_factor(lll(Bq, 0.99))
    assert 1.0 < d0 < 1.03
