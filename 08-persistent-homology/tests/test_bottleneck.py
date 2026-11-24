from itertools import permutations

import numpy as np

from topo.bottleneck import bottleneck
from topo.complex import pairwise, rips
from topo.homology import persistence


def brute(A, B):
    """Try every matching of A ∪ diag(B) against B ∪ diag(A)."""
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    left = [("p", a) for a in A] + [("d", b) for b in B]
    right = [("p", b) for b in B] + [("d", a) for a in A]
    best = np.inf
    for perm in permutations(range(len(right))):
        cost = 0.0
        for (lk, l), j in zip(left, perm):
            rk, r = right[j]
            if lk == "p" and rk == "p":
                c = max(abs(l[0] - r[0]), abs(l[1] - r[1]))
            elif lk == "p":
                c = (l[1] - l[0]) / 2 if r is l or np.array_equal(r, l) else np.inf
            elif rk == "p":
                c = (r[1] - r[0]) / 2 if np.array_equal(r, l) else np.inf
            else:
                c = 0.0
            cost = max(cost, c)
        best = min(best, cost)
    return best


def test_small_examples():
    assert bottleneck([[0, 1]], [[0, 1]]) == 0
    assert bottleneck([[0, 1], [0.2, 0.5]], [[0.1, 1.1]]) == 0.15
    assert bottleneck([[0, 4]], []) == 2
    assert bottleneck([], []) == 0


def test_against_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(40):
        m, n = rng.integers(0, 4, size=2)
        A = np.sort(rng.uniform(0, 3, (m, 2)), axis=1)
        B = np.sort(rng.uniform(0, 3, (n, 2)), axis=1)
        assert abs(bottleneck(A, B) - brute(A, B)) < 1e-12


def test_metric_properties():
    rng = np.random.default_rng(1)
    Ds = [np.sort(rng.uniform(0, 2, (rng.integers(1, 6), 2)), axis=1) for _ in range(5)]
    for A in Ds:
        assert bottleneck(A, A) == 0
        for B in Ds:
            assert abs(bottleneck(A, B) - bottleneck(B, A)) < 1e-12
            for C in Ds:
                assert bottleneck(A, C) <= bottleneck(A, B) + bottleneck(B, C) + 1e-12


def test_infinite_bars():
    assert bottleneck([[0, np.inf]], [[0.3, np.inf]]) == 0.3
    assert bottleneck([[0, np.inf]], []) == np.inf


def test_stability():
    """Moving points changes every distance by at most ‖ΔD‖∞, and the diagrams by no more than that."""
    rng = np.random.default_rng(2)
    for _ in range(8):
        X = rng.normal(size=(30, 2))
        Y = X + rng.normal(scale=0.05, size=X.shape)
        bound = np.abs(pairwise(X) - pairwise(Y)).max()
        for k in (0, 1):
            a = persistence(rips(X, 2), True, 1).diagram(k)
            b = persistence(rips(Y, 2), True, 1).diagram(k)
            assert bottleneck(a, b) <= bound + 1e-12
