"""Independent checks on the persistence algorithm, sharing none of its pairing logic.

H₀ by Kruskal: in a Rips filtration, components merge exactly at the edges of a minimum spanning tree, so the finite
H₀ deaths are the MST edge lengths.

Every dimension by ranks: the persistent Betti number β_k^{a,b} (classes born by step a still alive at step b) is
    dim Z_k(K_a) − dim(Z_k(K_a) ∩ B_k(K_b)),
and a barcode is correct exactly when, for every a ≤ b, the number of bars with birth ≤ a < b < death equals it.
Here Z_k(K_a) comes from a kernel basis (column reduction tracking the combinations), and the intersection from
dim(U ∩ V) = dim U + dim V − dim(U + V), all by plain ranks over Z/2.
"""

from __future__ import annotations

import numpy as np

from .complex import Filtration
from .homology import boundary_columns, rank_z2


def kruskal_deaths(D) -> np.ndarray:
    D = np.asarray(D)
    n = len(D)
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(D[iu, ju], kind="stable")
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deaths = []
    for o in order:
        a, b = find(int(iu[o])), find(int(ju[o]))
        if a != b:
            parent[a] = b
            deaths.append(D[iu[o], ju[o]])
    return np.sort(np.array(deaths))


def _kernel(cols: list[int], idx: list[int]) -> list[int]:
    """Basis of the kernel of the columns `idx` (as bit-sets over the simplex positions in idx)."""
    pivots: dict[int, tuple[int, int]] = {}
    out = []
    for j in idx:
        c, v = cols[j], 1 << j
        while c:
            low = c.bit_length() - 1
            if low not in pivots:
                pivots[low] = (c, v)
                break
            pc, pv = pivots[low]
            c ^= pc
            v ^= pv
        if not c:
            out.append(v)
    return out


def persistent_betti(F: Filtration, k: int, a: int, b: int) -> int:
    """β_k^{a,b} for filtration steps a ≤ b (simplex positions), from ranks alone."""
    cols = boundary_columns(F)
    ks = [i for i in range(a + 1) if F.dims[i] == k]
    Z = _kernel(cols, ks)
    B = [cols[i] for i in range(b + 1) if F.dims[i] == k + 1]
    dimB = rank_z2(B)
    dimZB = rank_z2(Z + B)
    return len(Z) - (len(Z) + dimB - dimZB)


def check_barcode(F: Filtration, P, k: int, steps=None) -> bool:
    """Compare the barcode's counts with persistent Betti numbers at every pair of filtration values."""
    vals = np.unique(F.values) if steps is None else steps
    last = {v: int(np.nonzero(F.values <= v)[0].max()) for v in vals}
    bars = P.diagram(k, keep_zero=True)
    for ia, va in enumerate(vals):
        for vb in vals[ia:]:
            count = int(((bars[:, 0] <= va) & (bars[:, 1] > vb)).sum())
            if count != persistent_betti(F, k, last[va], last[vb]):
                return False
    return True
