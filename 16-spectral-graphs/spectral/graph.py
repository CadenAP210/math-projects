"""Graphs stored as sparse matrices in compressed sparse row (CSR) form, with NumPy only.

Row i of the adjacency matrix A lists the out-neighbours of i: indices[indptr[i]:indptr[i + 1]], with weights in
data. A product A x gathers x at the neighbours and adds them up per row; Aᵀ x scatters each x[i] to i's
neighbours. Both are one gather and one np.bincount, so a product costs O(n + m).

The matrices the library uses, for an undirected graph with degrees d (D = diag d):
    L = D − A                                      the Laplacian, positive semidefinite: xᵀLx = Σ_edges (xᵢ − xⱼ)²
    𝓛 = I − D^(−1/2) A D^(−1/2)                    the normalized Laplacian, eigenvalues in [0, 2]
    P = D⁻¹ A                                       the random walk, similar to I − 𝓛
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "graphs.npz"


class Graph:
    def __init__(self, n: int, src, dst, weights=None, directed: bool = False):
        """Build from an edge list. Undirected graphs store both directions. Self-loops are dropped and repeated
        edges are merged, adding their weights."""
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=float)
        keep = src != dst
        src, dst, w = src[keep], dst[keep], w[keep]
        if not directed:
            src, dst, w = np.concatenate([src, dst]), np.concatenate([dst, src]), np.concatenate([w, w])
        key = src * n + dst
        order = np.argsort(key, kind="stable")
        key, w = key[order], w[order]
        first = np.ones(len(key), bool)
        first[1:] = key[1:] != key[:-1]
        starts = np.flatnonzero(first)
        merged = np.add.reduceat(w, starts) if len(key) else w
        key = key[first]
        self.n = int(n)
        self.directed = directed
        self.rows = key // n
        self.indices = key % n
        self.data = merged
        self.indptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(self.rows, minlength=n), out=self.indptr[1:])
        self.out_degree = np.bincount(self.rows, weights=self.data, minlength=n)
        self.in_degree = np.bincount(self.indices, weights=self.data, minlength=n)

    # ------------------------------------------------------------------------------------------- basics

    @property
    def m(self) -> int:
        """Number of edges (each undirected edge once)."""
        return len(self.indices) if self.directed else len(self.indices) // 2

    @property
    def degree(self) -> np.ndarray:
        return self.out_degree

    def neighbors(self, i: int) -> np.ndarray:
        return self.indices[self.indptr[i]:self.indptr[i + 1]]

    def edges(self) -> np.ndarray:
        """Edge list, each undirected edge once with i < j."""
        e = np.stack([self.rows, self.indices], axis=1)
        return e if self.directed else e[e[:, 0] < e[:, 1]]

    def matvec(self, x: np.ndarray) -> np.ndarray:
        """A x. Works on a vector or on the columns of an n × k block."""
        g = self.data[:, None] * x[self.indices] if x.ndim == 2 else self.data * x[self.indices]
        if x.ndim == 1:
            return np.bincount(self.rows, weights=g, minlength=self.n)
        return np.stack([np.bincount(self.rows, weights=g[:, j], minlength=self.n) for j in range(x.shape[1])], 1)

    def rmatvec(self, x: np.ndarray) -> np.ndarray:
        """Aᵀ x."""
        if x.ndim == 1:
            return np.bincount(self.indices, weights=self.data * x[self.rows], minlength=self.n)
        g = self.data[:, None] * x[self.rows]
        return np.stack([np.bincount(self.indices, weights=g[:, j], minlength=self.n) for j in range(x.shape[1])], 1)

    def dense(self) -> np.ndarray:
        a = np.zeros((self.n, self.n))
        a[self.rows, self.indices] = self.data
        return a

    # ------------------------------------------------------------------------------------------- matrices

    def laplacian(self, x: np.ndarray) -> np.ndarray:
        """L x = D x − A x."""
        d = self.degree if x.ndim == 1 else self.degree[:, None]
        return d * x - self.matvec(x)

    def normalized_adjacency(self, x: np.ndarray) -> np.ndarray:
        """D^(−1/2) A D^(−1/2) x. Isolated vertices are treated as having degree 1 (their row is zero anyway)."""
        s = 1 / np.sqrt(np.where(self.degree > 0, self.degree, 1))
        if x.ndim == 2:
            s = s[:, None]
        return s * self.matvec(s * x)

    def normalized_laplacian(self, x: np.ndarray) -> np.ndarray:
        """𝓛 x = x − D^(−1/2) A D^(−1/2) x."""
        return x - self.normalized_adjacency(x)

    def laplacian_dense(self, normalized: bool = False) -> np.ndarray:
        a = self.dense()
        d = a.sum(1)
        if not normalized:
            return np.diag(d) - a
        s = 1 / np.sqrt(np.where(d > 0, d, 1))
        return np.eye(self.n) - s[:, None] * a * s[None, :]

    # ------------------------------------------------------------------------------------------- structure

    def undirected(self) -> "Graph":
        """Forget directions: i ~ j when either link exists, with weight 1."""
        e = np.unique(np.sort(np.stack([self.rows, self.indices], 1), axis=1), axis=0)
        return Graph(self.n, e[:, 0], e[:, 1])

    def components(self) -> np.ndarray:
        """Connected component label of each vertex (ignoring direction), by repeated min-label propagation
        along edges, with pointer jumping so that it takes O(log n) rounds rather than O(diameter)."""
        label = np.arange(self.n)
        while True:
            lo = np.minimum(label[self.rows], label[self.indices])
            new = label.copy()
            np.minimum.at(new, self.rows, lo)
            np.minimum.at(new, self.indices, lo)
            new = new[new]  # jump to the label's label
            while True:
                nxt = new[new]
                if np.array_equal(nxt, new):
                    break
                new = nxt
            if np.array_equal(new, label):
                break
            label = new
        _, out = np.unique(label, return_inverse=True)
        return out

    def largest_component(self) -> np.ndarray:
        """Vertices of the largest connected component, sorted."""
        c = self.components()
        return np.flatnonzero(c == np.bincount(c).argmax())

    def subgraph(self, nodes) -> "Graph":
        nodes = np.asarray(nodes)
        new = np.full(self.n, -1)
        new[nodes] = np.arange(len(nodes))
        keep = (new[self.rows] >= 0) & (new[self.indices] >= 0)
        src, dst, w = new[self.rows[keep]], new[self.indices[keep]], self.data[keep]
        if not self.directed:
            half = src < dst
            src, dst, w = src[half], dst[half], w[half]
        return Graph(len(nodes), src, dst, w, directed=self.directed)

    def strongly_connected(self) -> np.ndarray:
        """Strongly connected component of each vertex (directed graphs), by an iterative Tarjan's algorithm."""
        n = self.n
        index = np.full(n, -1)
        low = np.zeros(n, dtype=np.int64)
        on_stack = np.zeros(n, bool)
        comp = np.full(n, -1)
        stack: list[int] = []
        counter = 0
        ncomp = 0
        indptr, indices = self.indptr, self.indices
        for root in range(n):
            if index[root] >= 0:
                continue
            work = [(root, indptr[root])]
            index[root] = low[root] = counter
            counter += 1
            stack.append(root)
            on_stack[root] = True
            while work:
                v, k = work[-1]
                if k < indptr[v + 1]:
                    work[-1] = (v, k + 1)
                    w = indices[k]
                    if index[w] < 0:
                        index[w] = low[w] = counter
                        counter += 1
                        stack.append(w)
                        on_stack[w] = True
                        work.append((w, indptr[w]))
                    elif on_stack[w]:
                        low[v] = min(low[v], index[w])
                    continue
                work.pop()
                if work:
                    u = work[-1][0]
                    low[u] = min(low[u], low[v])
                if low[v] == index[v]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = ncomp
                        if w == v:
                            break
                    ncomp += 1
        return comp


# ------------------------------------------------------------------------------------------- datasets

def _npz():
    return np.load(DATA, allow_pickle=False)


def load(name: str, directed: bool = False, largest: bool = True):
    """One of the bundled networks: 'karate', 'email', 'polblogs' or 'wiki'. Returns (graph, info), where info
    holds 'labels', 'nodes' (original ids of the kept vertices) and, where available, 'names' and 'label_names'.
    With largest=True the graph is cut down to its largest (weakly) connected component."""
    z = _npz()
    n = int(z[f"{name}_n"])
    e = np.unique(np.stack([z[f"{name}_src"], z[f"{name}_dst"]], 1), axis=0)  # a repeated link counts once
    g = Graph(n, e[:, 0], e[:, 1], directed=directed)
    if not directed:
        g = g.undirected()
    nodes = g.largest_component() if largest else np.arange(n)
    if len(nodes) < n:
        g = g.subgraph(nodes)
    info = {"nodes": nodes, "labels": z[f"{name}_labels"][nodes]}
    for k in ("names", "label_names"):
        if f"{name}_{k}" in z.files:
            v = z[f"{name}_{k}"]
            info[k] = v[nodes] if k == "names" else v
    return g, info


# ------------------------------------------------------------------------------------------- generators

def erdos_renyi(n: int, p: float, rng: np.random.Generator) -> Graph:
    i, j = np.triu_indices(n, 1)
    keep = rng.random(len(i)) < p
    return Graph(n, i[keep], j[keep])


def stochastic_block(sizes, p_in: float, p_out: float, rng: np.random.Generator) -> tuple[Graph, np.ndarray]:
    labels = np.repeat(np.arange(len(sizes)), sizes)
    n = len(labels)
    i, j = np.triu_indices(n, 1)
    p = np.where(labels[i] == labels[j], p_in, p_out)
    keep = rng.random(len(i)) < p
    return Graph(n, i[keep], j[keep]), labels


def random_regular(n: int, d: int, rng: np.random.Generator, tries: int = 200) -> Graph:
    """A random d-regular simple graph by the pairing model, retrying until there are no loops or repeats."""
    for _ in range(tries):
        stubs = rng.permutation(np.repeat(np.arange(n), d))
        a, b = stubs[0::2], stubs[1::2]
        if np.any(a == b):
            continue
        e = np.sort(np.stack([a, b], 1), axis=1)
        if len(np.unique(e, axis=0)) == len(e):
            return Graph(n, e[:, 0], e[:, 1])
    raise RuntimeError("no simple pairing found")


def path(n: int) -> Graph:
    return Graph(n, np.arange(n - 1), np.arange(1, n))


def cycle(n: int) -> Graph:
    return Graph(n, np.arange(n), (np.arange(n) + 1) % n)


def complete(n: int) -> Graph:
    i, j = np.triu_indices(n, 1)
    return Graph(n, i, j)


def barbell(k: int, bridge: int = 0) -> Graph:
    """Two complete graphs on k vertices joined by a path with `bridge` inner vertices."""
    i, j = np.triu_indices(k, 1)
    src = [i, i + k + bridge]
    dst = [j, j + k + bridge]
    chain = np.concatenate([[k - 1], k + np.arange(bridge), [k + bridge]])
    src.append(chain[:-1])
    dst.append(chain[1:])
    return Graph(2 * k + bridge, np.concatenate(src), np.concatenate(dst))


def grid(r: int, c: int) -> Graph:
    idx = np.arange(r * c).reshape(r, c)
    src = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    dst = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    return Graph(r * c, src, dst)


def hypercube(d: int) -> Graph:
    n = 1 << d
    v = np.arange(n)
    src = np.concatenate([v[(v >> b) & 1 == 0] for b in range(d)])
    dst = np.concatenate([v[(v >> b) & 1 == 0] | (1 << b) for b in range(d)])
    return Graph(n, src, dst)
