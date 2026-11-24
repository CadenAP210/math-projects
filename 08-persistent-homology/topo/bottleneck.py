"""Bottleneck distance between persistence diagrams.

d_B(A, B) = min over matchings of max ‖a − m(a)‖∞, where any point may instead go to the diagonal at cost
(death − birth)/2. Stability (Cohen-Steiner, Edelsbrunner, Harer 2007; Chazal et al. for Rips): if two point
clouds correspond with every distance changed by at most δ, their Rips diagrams are within bottleneck distance δ.

Computation: the answer is one of the candidate costs, so binary search over them with a bipartite perfect-matching
test (augmenting paths). Each side gets copies of the other side's diagonal projections, which match each other
for free.
"""

from __future__ import annotations

import numpy as np


def _matchable(cost: np.ndarray, eps: float) -> bool:
    n = len(cost)
    ok = cost <= eps + 1e-12
    adj = [np.nonzero(ok[i])[0].tolist() for i in range(n)]
    match_r = [-1] * n

    def augment(u, seen):
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_r[v] < 0 or augment(match_r[v], seen):
                    match_r[v] = u
                    return True
        return False

    import sys

    sys.setrecursionlimit(max(1000, 4 * n + 100))
    for u in range(n):
        if not augment(u, [False] * n):
            return False
    return True


def bottleneck(A, B) -> float:
    A = np.asarray(A, dtype=float).reshape(-1, 2)
    B = np.asarray(B, dtype=float).reshape(-1, 2)
    Ainf, Binf = A[np.isinf(A[:, 1])], B[np.isinf(B[:, 1])]
    if len(Ainf) != len(Binf):
        return float("inf")
    inf_cost = float(np.abs(np.sort(Ainf[:, 0]) - np.sort(Binf[:, 0])).max()) if len(Ainf) else 0.0
    A, B = A[np.isfinite(A[:, 1])], B[np.isfinite(B[:, 1])]
    m, n = len(A), len(B)
    if m + n == 0:
        return inf_cost
    N = m + n
    big = np.inf
    C = np.full((N, N), big)
    # A points against B points
    if m and n:
        C[:m, :n] = np.maximum(np.abs(A[:, None, 0] - B[None, :, 0]), np.abs(A[:, None, 1] - B[None, :, 1]))
    # A points to the diagonal (columns n.., one slot each)
    for i in range(m):
        C[i, n + i] = (A[i, 1] - A[i, 0]) / 2
    # diagonal slots of B's points (rows m..) take B points
    for j in range(n):
        C[m + j, j] = (B[j, 1] - B[j, 0]) / 2
    C[m:, n:] = 0.0
    cands = np.unique(C[np.isfinite(C)])
    lo, hi = 0, len(cands) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _matchable(C, cands[mid]):
            hi = mid
        else:
            lo = mid + 1
    return max(float(cands[lo]), inf_cost)
