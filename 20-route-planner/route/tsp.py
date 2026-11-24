"""Ordering the stops of a trip: Held–Karp exactly, nearest neighbour, 2-opt and Or-opt.

Travel times are asymmetric (one-way streets, turn restrictions), so every routine here works on a full
n x n matrix D where D[i][j] may differ from D[j][i]. Stop 0 is where the trip starts. Three shapes of trip:

    "loop"   come back to stop 0 at the end
    "fixed"  end at the last stop given
    "open"   end wherever is quickest
"""

from __future__ import annotations

import itertools
import math

import numpy as np

INF = math.inf


def tour_cost(D, seq, mode="loop"):
    c = sum(D[a][b] for a, b in zip(seq, seq[1:]))
    if mode == "loop" and len(seq) > 1:
        c += D[seq[-1]][seq[0]]
    return c


def held_karp(D, mode="loop"):
    """Exact optimum by dynamic programming over subsets, O(n^2 2^n) time and O(n 2^n) memory.

    C(S, j) is the cheapest way to leave stop 0, visit exactly the set S of other stops, and stand at j in S:
        C({j}, j) = D[0][j],    C(S, j) = min over k in S - {j} of C(S - {j}, k) + D[k][j].
    Every optimal route ends with some last step k -> j, and the part before it must itself be optimal for
    S - {j} ending at k (otherwise swapping in a better prefix would improve the route), which is the
    recurrence. Vectorised over all subsets of one size at a time.
    """
    D = np.asarray(D, float)
    n = len(D)
    if n <= 2:
        seq = list(range(n))
        return tour_cost(D, seq, mode), seq
    others = list(range(1, n - 1)) if mode == "fixed" else list(range(1, n))
    m = len(others)
    idx = np.array(others)
    full = (1 << m) - 1
    C = np.full((1 << m, m), INF)
    P = np.full((1 << m, m), -1, dtype=np.int64)
    for j in range(m):
        C[1 << j, j] = D[0, idx[j]]
    Dm = D[np.ix_(idx, idx)]  # Dm[k, j] = D[others[k]][others[j]]
    masks = np.arange(1 << m)
    pop = np.array([bin(x).count("1") for x in range(1 << m)])
    for size in range(2, m + 1):
        S = masks[pop == size]
        for j in range(m):
            Sj = S[(S >> j) & 1 == 1]
            prev = Sj ^ (1 << j)
            cand = C[prev] + Dm[:, j][None, :]  # through every possible previous stop k
            cand[(prev[:, None] >> np.arange(m)[None, :]) & 1 == 0] = INF
            k = np.argmin(cand, axis=1)
            C[Sj, j] = cand[np.arange(len(Sj)), k]
            P[Sj, j] = k
    if mode == "loop":
        finish = C[full] + D[idx, 0]
    elif mode == "fixed":
        finish = C[full] + D[idx, n - 1]
    else:
        finish = C[full].copy()
    j = int(np.argmin(finish))
    best = float(finish[j])
    order, S = [], full
    while j >= 0:
        order.append(others[j])
        k = int(P[S, j])
        S ^= 1 << j
        j = k
    seq = [0] + order[::-1] + ([n - 1] if mode == "fixed" else [])
    return best, seq


def brute_force(D, mode="loop"):
    n = len(D)
    middle = list(range(1, n - 1)) if mode == "fixed" else list(range(1, n))
    best, arg = INF, None
    for p in itertools.permutations(middle):
        seq = [0, *p] + ([n - 1] if mode == "fixed" else [])
        c = tour_cost(D, seq, mode)
        if c < best:
            best, arg = c, seq
    return best, arg


def nearest_neighbour(D, mode="loop"):
    n = len(D)
    free = set(range(1, n - 1) if mode == "fixed" else range(1, n))
    seq = [0]
    while free:
        nxt = min(free, key=lambda j: D[seq[-1]][j])
        seq.append(nxt)
        free.remove(nxt)
    if mode == "fixed" and n > 1:
        seq.append(n - 1)
    return seq


def _movable(seq, mode):
    """Positions whose stop may move: never the start, and not the fixed end."""
    return 1, len(seq) - (1 if mode == "fixed" else 0)


def two_opt(D, seq, mode="loop"):
    """Reverse seq[i..j] while that helps. With asymmetric costs a reversed segment is driven the other
    way, so its inside cost changes too; prefix sums of forward and backward costs make each move O(1)."""
    seq = list(seq)
    lo, hi = _movable(seq, mode)
    improved = True
    while improved:
        improved = False
        n = len(seq)
        fwd = [0.0] * n  # fwd[k] = cost of seq[0..k] driven forward
        bwd = [0.0] * n  # bwd[k] = cost of seq[0..k] driven backward
        for k in range(1, n):
            fwd[k] = fwd[k - 1] + D[seq[k - 1]][seq[k]]
            bwd[k] = bwd[k - 1] + D[seq[k]][seq[k - 1]]
        closing = mode == "loop"
        for i in range(lo, hi - 1):
            for j in range(i + 1, hi):
                before = seq[i - 1]
                after = seq[j + 1] if j + 1 < n else (seq[0] if closing else None)
                old = D[before][seq[i]] + (fwd[j] - fwd[i]) + (D[seq[j]][after] if after is not None else 0)
                new = D[before][seq[j]] + (bwd[j] - bwd[i]) + (D[seq[i]][after] if after is not None else 0)
                if new < old - 1e-9:
                    seq[i : j + 1] = seq[i : j + 1][::-1]
                    improved = True
                    break
            if improved:
                break
    return seq


def or_opt(D, seq, mode="loop", max_len=3):
    """Move a run of 1 to 3 consecutive stops to another place in the route (kept in the same direction,
    or reversed), while that helps."""
    seq = list(seq)
    improved = True
    while improved:
        improved = False
        base = tour_cost(D, seq, mode)
        lo, hi = _movable(seq, mode)
        for L in range(1, max_len + 1):
            for i in range(lo, hi - L + 1):
                run = seq[i : i + L]
                rest = seq[:i] + seq[i + L :]
                rlo, rhi = _movable(rest, mode)
                for k in range(rlo, rhi + 1):
                    if k == i:
                        continue
                    for piece in (run, run[::-1]) if L > 1 else (run,):
                        cand = rest[:k] + piece + rest[k:]
                        c = tour_cost(D, cand, mode)
                        if c < base - 1e-9:
                            seq, base, improved = cand, c, True
                            break
                    if improved:
                        break
                if improved:
                    break
            if improved:
                break
    return seq


def local_search(D, seq, mode="loop"):
    """Alternate 2-opt and Or-opt until neither finds an improvement."""
    while True:
        before = tour_cost(D, seq, mode)
        seq = or_opt(D, two_opt(D, seq, mode), mode)
        if tour_cost(D, seq, mode) >= before - 1e-9:
            return seq


def heuristic(D, mode="loop", restarts=0, seed=0):
    """Nearest neighbour polished by local search; optional random restarts keep the best."""
    best = local_search(D, nearest_neighbour(D, mode), mode)
    rng = np.random.default_rng(seed)
    for _ in range(restarts):
        n = len(D)
        middle = list(range(1, n - 1) if mode == "fixed" else range(1, n))
        rng.shuffle(middle)
        seq = local_search(D, [0, *middle] + ([n - 1] if mode == "fixed" else []), mode)
        if tour_cost(D, seq, mode) < tour_cost(D, best, mode):
            best = seq
    return tour_cost(D, best, mode), best


def plan(D, mode="loop", exact_limit=13):
    """Exact for small trips, heuristic beyond. Returns (cost, order, method)."""
    if len(D) <= exact_limit:
        c, seq = held_karp(D, mode)
        return c, seq, "held-karp"
    c, seq = heuristic(D, mode, restarts=8)
    return c, seq, "2-opt + or-opt"
