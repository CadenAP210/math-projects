"""Spectral clustering, modularity, and ways to score a clustering against known communities.

Why the Fiedler vector splits a graph: for a set S, the indicator-like vector x = 1_S − (vol S / vol V) 1 gives
xᵀLx = cut(S) · (something fixed), so minimizing a normalized cut over sets is minimizing a Rayleigh quotient over
±-valued vectors. Dropping the ±-constraint leaves the smallest nontrivial eigenvector of the (normalized)
Laplacian. Rounding it back to a set by trying every threshold (a sweep) is what the Cheeger inequality controls.

For k clusters, Ng, Jordan and Weiss take the k smallest eigenvectors of 𝓛 as coordinates, scale each row to unit
length, and run k-means on the rows.

Modularity Q = (1/2m) Σᵢⱼ (Aᵢⱼ − dᵢdⱼ/2m) δ(cᵢ, cⱼ) measures how many more edges fall inside the groups than in a
random graph with the same degrees. Newman's leading-eigenvector method splits by the sign of the top eigenvector of
B = A − ddᵀ/2m, which is again a relaxed ±1 problem; Louvain greedily moves vertices between groups.
"""

from __future__ import annotations

import numpy as np

from .eigen import lanczos
from .graph import Graph

# ------------------------------------------------------------------------------------------- k-means


def kmeans(x: np.ndarray, k: int, rng=None, n_init: int = 10, max_iter: int = 300):
    """Lloyd's k-means with k-means++ seeding, best of n_init runs by inertia. Returns (labels, centres, inertia)."""
    rng = np.random.default_rng(0) if rng is None else rng
    best = None
    for _ in range(n_init):
        centres = _plus_plus(x, k, rng)
        labels = np.zeros(len(x), int)
        for it in range(max_iter):
            d = ((x[:, None, :] - centres[None]) ** 2).sum(2)
            new = d.argmin(1)
            if it and np.array_equal(new, labels):
                break
            labels = new
            for j in range(k):
                members = x[labels == j]
                # An emptied cluster restarts at the point farthest from its centre.
                centres[j] = members.mean(0) if len(members) else x[d.min(1).argmax()]
        inertia = float(((x - centres[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (labels.copy(), centres.copy(), inertia)
    return best


def _plus_plus(x: np.ndarray, k: int, rng) -> np.ndarray:
    centres = [x[rng.integers(len(x))]]
    d = ((x - centres[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d / d.sum() if d.sum() > 0 else np.full(len(x), 1 / len(x))
        c = x[rng.choice(len(x), p=p)]
        centres.append(c)
        d = np.minimum(d, ((x - c) ** 2).sum(1))
    return np.array(centres, float)


# ------------------------------------------------------------------------------------------- spectral


def regularized_laplacian(g: Graph, tau: float):
    """𝓛_τ = I − D_τ^(−1/2) (A + (τ/n) 11ᵀ) D_τ^(−1/2) with D_τ = D + τI (Qin and Rohe, 2013), as an operator.
    τ = 0 is the ordinary normalized Laplacian. Adding a weak edge of weight τ/n between every pair keeps
    low-degree vertices on the fringe from producing eigenvectors that live on a handful of vertices. Returns the
    operator and the scaling D_τ^(−1/2)."""
    if tau == 0:
        return g.normalized_laplacian, 1 / np.sqrt(np.where(g.degree > 0, g.degree, 1))
    s = 1 / np.sqrt(g.degree + tau)
    n = g.n

    def op(x):
        y = s * x if x.ndim == 1 else s[:, None] * x
        a = g.matvec(y) + tau / n * y.sum(0)
        return x - (s * a if x.ndim == 1 else s[:, None] * a)

    return op, s


def spectral_embedding(g: Graph, k: int, rng=None, tau: float = 0.0):
    """The k smallest eigenpairs of the (regularized) normalized Laplacian, including the trivial one, by Lanczos."""
    op, _ = regularized_laplacian(g, tau)
    vals, vecs, _ = lanczos(op, g.n, k=k, max_steps=min(g.n, 40 * k + 200), rng=rng)
    return vals, vecs


def fiedler(g: Graph, normalized: bool = True, rng=None, tau: float = 0.0):
    """λ₂ and the Fiedler vector. With normalized=True it is the eigenvector of 𝓛 (or 𝓛_τ) mapped back to the
    random-walk form D^(−1/2) v, whose sweep cuts are the ones Cheeger's inequality is about."""
    if normalized:
        op, scale = regularized_laplacian(g, tau)
        vals, vecs, _ = lanczos(op, g.n, k=2, max_steps=min(g.n, 400), rng=rng)
        v = vecs[:, 1] * scale
    else:
        vals, vecs, _ = lanczos(g.laplacian, g.n, k=2, max_steps=min(g.n, 400), rng=rng)
        v = vecs[:, 1]
    v = v / np.linalg.norm(v)
    # Fix the sign so results are reproducible: the largest entry is positive.
    return float(vals[1]), v * np.sign(v[np.argmax(np.abs(v))])


def prefix_conductance(g: Graph, order: np.ndarray) -> np.ndarray:
    """Conductance of every prefix of `order` (which may list only some vertices). When vertex u joins S, each edge
    to a vertex already in S stops being cut and each other edge starts being cut, so all prefixes together cost
    O(m)."""
    order = np.asarray(order)
    pos = np.full(g.n, len(order))
    pos[order] = np.arange(len(order))
    rows = pos[g.rows]
    mine = rows < len(order)
    earlier = pos[g.indices[mine]] < rows[mine]
    w = np.where(earlier, -g.data[mine], g.data[mine])
    cut = np.cumsum(np.bincount(rows[mine], weights=w, minlength=len(order)))
    vol = np.cumsum(g.degree[order])
    denom = np.minimum(vol, g.degree.sum() - vol)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(denom > 0, cut / denom, np.inf)
    return phi


def sweep_cut(g: Graph, score: np.ndarray, normalize_by_degree: bool = False):
    """Sort vertices by score and try every prefix S as a cut. Returns (best set, its conductance, the conductance
    of every prefix). Conductance φ(S) = cut(S) / min(vol S, vol V∖S)."""
    s = score / np.where(g.degree > 0, g.degree, 1) if normalize_by_degree else score
    order = np.argsort(-s, kind="stable")
    phi = prefix_conductance(g, order)
    best = int(np.argmin(phi))
    return order[:best + 1], float(phi[best]), phi


def conductance(g: Graph, members) -> float:
    inside = np.zeros(g.n, bool)
    inside[np.asarray(members)] = True
    cut = g.data[inside[g.rows] & ~inside[g.indices]].sum()
    vol = g.degree[inside].sum()
    denom = min(vol, g.degree.sum() - vol)
    return float(cut / denom) if denom > 0 else float("inf")


def spectral_clustering(g: Graph, k: int, rng=None, n_init: int = 10, tau: float = 0.0):
    """Ng–Jordan–Weiss: rows of the first k eigenvectors of 𝓛 (or 𝓛_τ), scaled to unit length, clustered by
    k-means."""
    rng = np.random.default_rng(0) if rng is None else rng
    _, vecs = spectral_embedding(g, k, rng=rng, tau=tau)
    rows = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-300)
    labels, _, _ = kmeans(rows, k, rng=rng, n_init=n_init)
    return labels


def fiedler_split(g: Graph, rng=None, sweep: bool = False, tau: float = 0.0):
    """Two groups from the Fiedler vector: by sign, or (sweep=True) at the sweep cut of lowest conductance."""
    _, v = fiedler(g, rng=rng, tau=tau)
    if not sweep:
        return (v > 0).astype(int)
    members, _, _ = sweep_cut(g, v)
    out = np.zeros(g.n, int)
    out[members] = 1
    return out


# ------------------------------------------------------------------------------------------- modularity


def modularity(g: Graph, labels) -> float:
    labels = np.asarray(labels)
    two_m = g.data.sum()
    inside = g.data[labels[g.rows] == labels[g.indices]].sum()
    vol = np.bincount(labels, weights=g.degree)
    return float(inside / two_m - ((vol / two_m) ** 2).sum())


def leading_eigenvector(g: Graph, rng=None, min_gain: float = 1e-9):
    """Newman's spectral modularity method: split each group by the sign of the leading eigenvector of its
    generalized modularity matrix B⁽ᵍ⁾ᵢⱼ = Bᵢⱼ − δᵢⱼ Σ_{k∈g} Bᵢₖ, and keep splitting while modularity rises."""
    rng = np.random.default_rng(0) if rng is None else rng
    labels = np.zeros(g.n, int)
    two_m = g.data.sum()
    d = g.degree
    queue = [np.arange(g.n)]
    next_label = 1
    while queue:
        members = queue.pop()
        if len(members) < 3:
            continue
        sub = g.subgraph(members)
        dg = d[members]
        # Row sums of B restricted to the group: (A_g 1)_i − dᵢ (Σ_g d) / 2m.
        rowsum = sub.degree - dg * dg.sum() / two_m

        def bmat(x, sub=sub, dg=dg, rowsum=rowsum):
            return sub.matvec(x) - dg * (dg @ x) / two_m - rowsum * x

        vals, vecs, _ = lanczos(bmat, len(members), k=1, which="largest", max_steps=min(len(members), 300), rng=rng)
        if vals[0] <= 1e-10:
            continue
        s = np.where(vecs[:, 0] >= 0, 1.0, -1.0)
        gain = s @ bmat(s) / (2 * two_m)
        if gain <= min_gain or np.all(s == s[0]):
            continue
        a, b = members[s > 0], members[s < 0]
        labels[b] = next_label
        next_label += 1
        queue += [a, b]
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def louvain(g: Graph, rng=None, max_levels: int = 10):
    """Blondel et al.'s method: move single vertices to the neighbouring group with the largest modularity gain
    until nothing moves, collapse each group to a vertex, and repeat."""
    rng = np.random.default_rng(0) if rng is None else rng
    labels = np.arange(g.n)
    cur = g
    for _ in range(max_levels):
        part = _louvain_level(cur, rng)
        _, part = np.unique(part, return_inverse=True)
        if part.max() + 1 == cur.n:
            break
        labels = part[labels]
        # Collapse: edge weights between groups, with weights inside a group kept as a self-loop's worth of degree.
        k = part.max() + 1
        key = part[cur.rows] * k + part[cur.indices]
        w = np.bincount(key, weights=cur.data, minlength=k * k).reshape(k, k)
        i, j = np.nonzero(np.triu(w, 1))
        new = Graph(k, i, j, w[i, j])
        new._self = np.diag(w).copy() + (getattr(cur, "_self", np.zeros(cur.n)) @ _onehot(part, k))
        cur = new
    _, labels = np.unique(labels, return_inverse=True)
    return labels


def _onehot(part, k):
    m = np.zeros((len(part), k))
    m[np.arange(len(part)), part] = 1
    return m


def _louvain_level(g: Graph, rng) -> np.ndarray:
    self_w = getattr(g, "_self", np.zeros(g.n))
    deg = g.degree + self_w  # a vertex's total weight, counting edges collapsed inside it
    two_m = deg.sum()
    comm = np.arange(g.n)
    tot = deg.copy()
    moved = True
    while moved:
        moved = False
        for v in rng.permutation(g.n):
            nb = g.indices[g.indptr[v]:g.indptr[v + 1]]
            w = g.data[g.indptr[v]:g.indptr[v + 1]]
            links: dict[int, float] = {}
            for c, x in zip(comm[nb].tolist(), w.tolist()):
                links[c] = links.get(c, 0.0) + x
            old = comm[v]
            tot[old] -= deg[v]
            best, best_gain = old, links.get(old, 0.0) - tot[old] * deg[v] / two_m
            for c, x in links.items():
                gain = x - tot[c] * deg[v] / two_m
                if gain > best_gain + 1e-12:
                    best, best_gain = c, gain
            comm[v] = best
            tot[best] += deg[v]
            if best != old:
                moved = True
    return comm


# ------------------------------------------------------------------------------------------- scores


def contingency(a, b) -> np.ndarray:
    _, a = np.unique(a, return_inverse=True)
    _, b = np.unique(b, return_inverse=True)
    c = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(c, (a, b), 1)
    return c


def matched_accuracy(truth, pred) -> float:
    """Share of vertices whose predicted group corresponds to their true group under the best one-to-one matching
    of groups (Hungarian algorithm)."""
    c = contingency(truth, pred)
    rows, cols = hungarian(-c)
    return float(c[rows, cols].sum() / c.sum())


def adjusted_rand(truth, pred) -> float:
    c = contingency(truth, pred)
    comb = lambda x: x * (x - 1) / 2
    n = c.sum()
    sum_ij = comb(c).sum()
    a, b = comb(c.sum(1)).sum(), comb(c.sum(0)).sum()
    expected = a * b / comb(n)
    top = (a + b) / 2
    return float((sum_ij - expected) / (top - expected)) if top != expected else 1.0


def nmi(truth, pred) -> float:
    """Normalized mutual information, I(T; P) / √(H(T) H(P))."""
    c = contingency(truth, pred)
    p = c / c.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    ha, hb = h(pa), h(pb)
    return float(mi / np.sqrt(ha * hb)) if ha > 0 and hb > 0 else 0.0


def hungarian(cost: np.ndarray):
    """Minimum-cost assignment for a rectangular cost matrix (rows ≤ cols after transposing if needed), by the
    O(n³) shortest augmenting path version of the Hungarian method. Returns (row indices, column indices)."""
    cost = np.asarray(cost, float)
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    n, m = cost.shape
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, int)  # p[j] = row (1-based) assigned to column j
    way = np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            cur = cost[i0 - 1] - u[i0] - v[1:]
            free = ~used[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][free] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    rows, cols = np.array(rows), np.array(cols)
    if transposed:
        rows, cols = cols, rows
    order = np.argsort(rows)
    return rows[order], cols[order]
