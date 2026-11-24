"""Boundary matrices over Z/2, Betti numbers, and the persistence algorithm.

Over Z/2 a column is a set of row indices, stored here as a Python integer bit-set: adding two columns is XOR, and
the lowest one (the largest row index present) is bit_length − 1. Python's arbitrary-precision XOR runs in C, so a
column addition costs one machine operation per 64 rows.

Betti numbers: β_k = dim ker ∂_k − dim im ∂_{k+1} = n_k − rank ∂_k − rank ∂_{k+1}.

Persistence (Edelsbrunner–Letscher–Zomorodian; Zomorodian–Carlsson): reduce the filtration-ordered boundary matrix
left to right, adding earlier columns to clear repeated lowest ones. If column j ends with lowest one i, simplex i
creates a class that simplex j destroys: a bar [value_i, value_j). A simplex whose column reduces to zero and that
is never a lowest one creates a class that lives forever.

Clearing (Chen–Kerber 2011): if column j has lowest one i, column i is certain to reduce to zero, so when dimensions
are reduced from the top down it can be zeroed without any work.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .complex import Filtration, from_simplices


def boundary_columns(F: Filtration) -> list[int]:
    cols = []
    for s in F.simplices:
        c = 0
        if len(s) > 1:
            for f in combinations(s, len(s) - 1):
                c |= 1 << F.index[f]
        cols.append(c)
    return cols


def rank_z2(cols) -> int:
    """Rank over Z/2 of a list of bit-set columns, by elimination on lowest ones."""
    pivots: dict[int, int] = {}
    r = 0
    for c in cols:
        while c:
            low = c.bit_length() - 1
            p = pivots.get(low)
            if p is None:
                pivots[low] = c
                r += 1
                break
            c ^= p
    return r


def betti(simplices) -> list[int]:
    """Betti numbers over Z/2 of a simplicial complex given by its top simplices."""
    F = from_simplices(simplices)
    cols = boundary_columns(F)
    top = int(F.dims.max())
    ranks = [rank_z2([cols[i] for i in np.nonzero(F.dims == k)[0]]) for k in range(top + 2)]
    return [F.count(k) - (ranks[k] if k > 0 else 0) - ranks[k + 1] for k in range(top + 1)]


@dataclass
class Persistence:
    pairs: list               # (birth index, death index) in filtration order
    essential: list           # birth indices of classes that never die
    additions: int            # column additions performed
    cleared: int              # columns skipped by clearing
    F: Filtration
    cycles: dict = None       # death simplex → representative cycle (filtration indices), if requested

    def cycle(self, death: int) -> list:
        return (self.cycles or {}).get(death, [])

    def diagram(self, dim: int, keep_zero: bool = False) -> np.ndarray:
        """Birth–death pairs in dimension `dim` as an array of (birth, death); death = inf for essential classes."""
        F = self.F
        out = [(F.values[b], F.values[d]) for b, d in self.pairs if F.dims[b] == dim]
        out += [(F.values[b], np.inf) for b in self.essential if F.dims[b] == dim]
        D = np.array(out, dtype=float).reshape(-1, 2)
        if not keep_zero:
            D = D[D[:, 1] > D[:, 0]]
        return D[np.lexsort((D[:, 1], D[:, 0]))] if len(D) else D


def _local(F: Filtration):
    """Position of each simplex among those of its own dimension (in filtration order), and the reverse map."""
    local = np.empty(len(F), dtype=np.int64)
    members = {}
    for k in range(int(F.dims.max()) + 1):
        idx = np.nonzero(F.dims == k)[0]
        local[idx] = np.arange(len(idx))
        members[k] = idx
    return local, members


def _bits(positions, size: int) -> int:
    """A Python integer with the given bits set, built through a packed byte array rather than bit by bit."""
    flags = np.zeros(size, dtype=bool)
    flags[positions] = True
    return int.from_bytes(np.packbits(flags, bitorder="little").tobytes(), "little")


def _faces(F: Filtration, members, k: int) -> np.ndarray:
    """For each k-simplex (in filtration order), the local indices of its k+1 facets, found by encoding every
    simplex as one integer key and binary-searching the sorted keys of the (k−1)-simplices."""
    S = np.array([F.simplices[i] for i in members[k]], dtype=np.int64).reshape(-1, k + 1)
    Q = np.array([F.simplices[i] for i in members[k - 1]], dtype=np.int64).reshape(-1, k)
    base = int(max(S.max(initial=0), Q.max(initial=0))) + 1

    def key(M):
        out = np.zeros(len(M), dtype=np.int64)
        for c in range(M.shape[1]):
            out = out * base + M[:, c]
        return out

    qk = key(Q)
    order = np.argsort(qk)
    sk = qk[order]
    out = np.empty((len(S), k + 1), dtype=np.int64)
    for drop in range(k + 1):
        fk = key(np.delete(S, drop, axis=1))
        out[:, drop] = order[np.searchsorted(sk, fk)]
    return out


def persistence(F: Filtration, clearing: bool = True, max_hom_dim: int | None = None,
                method: str = "homology", cycles: bool = False) -> Persistence:
    """Barcode of a filtration over Z/2.

    method="homology": reduce the boundary matrix ∂ column by column (the standard algorithm), with optional
    clearing, which works from the top dimension down.
    method="cohomology": reduce the coboundary matrix instead, processing simplices from last to first and taking
    each column's pivot at its earliest coface. The pairs are identical (de Silva, Morozov, Vejdemo-Johansson 2011),
    but clearing now runs from dimension 0 up: every edge that merges two components is skipped, and the top
    dimension never needs reducing at all.

    Classes in the top dimension of F can never be killed, so for a truncated Rips filtration pass
    max_hom_dim = max_dim − 1 to leave out those artificial infinite bars.

    cycles=True (homology only) keeps, for each finite bar, the reduced column of the simplex that kills it. That
    column is a boundary made of simplices present at birth time or later, and it is a cycle representing the
    class just before it dies: for an H₁ bar, a loop of edges around the hole.

    Bit-sets are indexed within one dimension at a time, so a column costs words in proportion to the number of
    simplices of the next dimension, not of the whole filtration."""
    top = int(F.dims.max())
    limit = top if max_hom_dim is None else max_hom_dim
    local, members = _local(F)
    pairs: list = []
    reps: dict = {}
    additions = cleared = 0
    if cycles and method != "homology":
        raise ValueError("representative cycles come from the homology reduction")
    if method == "homology":
        killed: set = set()
        dims = range(top, 0, -1) if clearing else range(1, top + 1)
        for k in dims:
            if k > limit + 1:
                continue
            faces = members[k - 1]
            facets = _faces(F, members, k).tolist()
            owner: dict = {}
            reduced: dict = {}
            for jl, j in enumerate(members[k].tolist()):
                if j in killed:
                    cleared += 1
                    continue
                c = 0
                for f in facets[jl]:
                    c |= 1 << f
                while c:
                    low = c.bit_length() - 1
                    o = owner.get(low)
                    if o is None:
                        owner[low] = j
                        reduced[j] = c
                        i = int(faces[low])
                        pairs.append((i, j))
                        if cycles:
                            reps[j] = [int(faces[b]) for b in range(c.bit_length()) if c >> b & 1]
                        if clearing:
                            killed.add(i)
                        break
                    c ^= reduced[o]
                    additions += 1
    elif method == "cohomology":
        # Most columns are apparent pairs: the earliest coface is free, so the column is never built. The few that
        # need additions become bit-sets over coface positions, built in one NumPy step; the pivot (earliest
        # coface) is the lowest set bit.
        killed = set()
        for k in range(0, min(limit, top - 1) + 1):
            cofaces = members[k + 1]
            # group cofaces by facet: sort (facet, coface) pairs once, then each column is a slice
            fac = _faces(F, members, k + 1)
            rows = fac.ravel()
            cols = np.repeat(np.arange(len(fac)), k + 2)
            order = np.lexsort((cols, rows))
            rows, cols = rows[order], cols[order]
            starts = np.searchsorted(rows, np.arange(len(members[k]) + 1))
            first = np.full(len(members[k]), -1)
            nonempty = starts[1:] > starts[:-1]
            first[nonempty] = cols[starts[:-1][nonempty]]  # earliest coface = pivot before any addition
            owner: dict = {}
            reduced: dict = {}
            for il in range(len(members[k]) - 1, -1, -1):
                i = int(members[k][il])
                if i in killed:
                    cleared += 1
                    continue
                if first[il] < 0:
                    continue
                if int(first[il]) not in owner:
                    # apparent pair: the pivot is free, no column needs building
                    low = int(first[il])
                    owner[low] = i
                    reduced[i] = None
                    j = int(cofaces[low])
                    pairs.append((i, j))
                    killed.add(j)
                    continue
                c = _bits(cols[starts[il]:starts[il + 1]], len(cofaces))
                while c:
                    low = (c & -c).bit_length() - 1
                    o = owner.get(low)
                    if o is None:
                        owner[low] = i
                        reduced[i] = c
                        j = int(cofaces[low])
                        pairs.append((i, j))
                        killed.add(j)  # the coface's own coboundary column must reduce to zero
                        break
                    r = reduced[o]
                    if r is None:  # materialise a column stored only by its pivot
                        ol = int(local[o])
                        r = reduced[o] = _bits(cols[starts[ol]:starts[ol + 1]], len(cofaces))
                    c ^= r
                    additions += 1
    else:
        raise ValueError(method)
    pairs.sort()
    paired = np.zeros(len(F), dtype=bool)
    if pairs:
        paired[np.array(pairs).ravel()] = True
    # unpaired simplices are cycles that are never filled in (in dimensions where the pairing is complete)
    essential = np.nonzero(~paired & (F.dims <= limit))[0].tolist()
    return Persistence(pairs, essential, additions, cleared, F, reps if cycles else None)
