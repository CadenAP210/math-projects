"""Gradient-boosted regression trees on binned features, NumPy only.

The same idea as LightGBM and scikit-learn's HistGradientBoosting, cut down: every feature is cut into at most
`max_bins` quantile bins once, trees are grown level by level, and for each level one `bincount` per feature
builds the gradient histograms of every open node at the same time. A split's gain is the usual second-order
one, G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ).

Two losses: squared error, and the pinball loss for a quantile τ. The pinball loss has no curvature, so (as in
scikit-learn) splits are chosen with unit hessians and each leaf's value is then reset to the τ-quantile of the
residuals that land in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class Binner:
    def __init__(self, max_bins: int = 64):
        self.max_bins = max_bins
        self.edges: list[np.ndarray] = []

    def fit(self, X: np.ndarray) -> "Binner":
        self.edges = []
        qs = np.linspace(0, 1, self.max_bins + 1)[1:-1]
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[np.isfinite(col)]
            u = np.unique(col)
            e = (u[:-1] + u[1:]) / 2 if len(u) <= self.max_bins else np.unique(np.quantile(col, qs))
            self.edges.append(e)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        B = np.empty(X.shape, dtype=np.int32)
        for j, e in enumerate(self.edges):
            B[:, j] = np.searchsorted(e, X[:, j], side="right")
        return B

    @property
    def nbins(self) -> int:
        return max(len(e) for e in self.edges) + 1


@dataclass
class Tree:
    feature: np.ndarray  # −1 for a leaf
    bin: np.ndarray      # go left when the sample's bin ≤ this
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray

    def predict(self, B: np.ndarray) -> np.ndarray:
        node = np.zeros(len(B), dtype=np.int64)
        while True:
            f = self.feature[node]
            inner = f >= 0
            if not inner.any():
                return self.value[node]
            idx = np.nonzero(inner)[0]
            n = node[idx]
            go_left = B[idx, self.feature[n]] <= self.bin[n]
            node[idx] = np.where(go_left, self.left[n], self.right[n])


@dataclass
class GBM:
    loss: str = "squared"  # or "quantile"
    tau: float = 0.5
    n_trees: int = 300
    learning_rate: float = 0.05
    max_depth: int = 6
    min_leaf: int = 40
    l2: float = 1.0
    subsample: float = 0.8
    max_bins: int = 64
    seed: int = 0
    trees: list = field(default_factory=list, repr=False)
    binner: Binner | None = field(default=None, repr=False)
    base: float = 0.0
    train_loss: list = field(default_factory=list, repr=False)

    # ------------------------------------------------------------ losses
    def _grad(self, y, f):
        if self.loss == "squared":
            return f - y
        return np.where(y < f, 1 - self.tau, -self.tau)

    def _loss(self, y, f):
        r = y - f
        if self.loss == "squared":
            return float(np.mean(r * r))
        return float(np.mean(np.maximum(self.tau * r, (self.tau - 1) * r)))

    # ------------------------------------------------------------ fitting
    def fit(self, X: np.ndarray, y: np.ndarray) -> "GBM":
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.binner = Binner(self.max_bins).fit(X)
        B = self.binner.transform(X)
        rng = np.random.default_rng(self.seed)
        self.base = float(np.mean(y) if self.loss == "squared" else np.quantile(y, self.tau))
        f = np.full(len(y), self.base)
        self.trees, self.train_loss = [], []
        for _ in range(self.n_trees):
            rows = np.nonzero(rng.random(len(y)) < self.subsample)[0] if self.subsample < 1 else np.arange(len(y))
            g = self._grad(y[rows], f[rows])
            tree = self._grow(B[rows], g, y[rows] - f[rows])
            self.trees.append(tree)
            f += self.learning_rate * tree.predict(B)
            self.train_loss.append(self._loss(y, f))
        return self

    def _grow(self, B: np.ndarray, g: np.ndarray, resid: np.ndarray) -> Tree:
        n, p = B.shape
        nb = self.binner.nbins
        lam = self.l2
        feature, binv, left, right, value = [-1], [0], [-1], [-1], [0.0]
        node_of = np.zeros(n, dtype=np.int64)  # node id of each sample
        open_nodes = [0]
        for depth in range(self.max_depth):
            if not open_nodes:
                break
            k = len(open_nodes)
            slot = np.full(len(feature), -1, dtype=np.int64)
            slot[open_nodes] = np.arange(k)
            s = slot[node_of]
            live = s >= 0
            sl, gl, Bl = s[live], g[live], B[live]
            G = np.bincount(sl, weights=gl, minlength=k)
            H = np.bincount(sl, minlength=k).astype(float)
            best_gain = np.zeros(k)
            best_feat = np.full(k, -1)
            best_bin = np.zeros(k, dtype=np.int64)
            parent = G**2 / (H + lam)
            for j in range(p):
                key = sl * nb + Bl[:, j]
                hg = np.bincount(key, weights=gl, minlength=k * nb).reshape(k, nb)
                hh = np.bincount(key, minlength=k * nb).reshape(k, nb).astype(float)
                GL, HL = np.cumsum(hg, axis=1)[:, :-1], np.cumsum(hh, axis=1)[:, :-1]
                GR, HR = G[:, None] - GL, H[:, None] - HL
                gain = GL**2 / (HL + lam) + GR**2 / (HR + lam) - parent[:, None]
                gain[(HL < self.min_leaf) | (HR < self.min_leaf)] = -np.inf
                b = np.argmax(gain, axis=1)
                gb = gain[np.arange(k), b]
                better = gb > best_gain + 1e-12
                best_gain[better], best_feat[better], best_bin[better] = gb[better], j, b[better]
            split = best_feat >= 0
            if not split.any():
                break
            new_open = []
            for i in np.nonzero(split)[0]:
                nd = open_nodes[i]
                L, R = len(feature), len(feature) + 1
                feature[nd], binv[nd], left[nd], right[nd] = int(best_feat[i]), int(best_bin[i]), L, R
                feature += [-1, -1]; binv += [0, 0]; left += [-1, -1]; right += [-1, -1]; value += [0.0, 0.0]
                new_open += [L, R]
            # send every sample in a node that split to its child, all at once
            fa, ba, la, ra = np.array(feature), np.array(binv), np.array(left), np.array(right)
            moving = np.nonzero(live)[0]
            moving = moving[split[s[moving]]]
            nd = node_of[moving]
            go_left = B[moving, fa[nd]] <= ba[nd]
            node_of[moving] = np.where(go_left, la[nd], ra[nd])
            open_nodes = new_open
        feature = np.array(feature)
        vals = np.zeros(len(feature))
        if self.loss == "squared":
            G = np.bincount(node_of, weights=g, minlength=len(feature))
            H = np.bincount(node_of, minlength=len(feature))
            vals = -G / (H + lam)
        else:
            # τ-quantile of the residuals in each leaf: sort by (leaf, residual) and index into each leaf's run
            order = np.lexsort((resid, node_of))
            counts = np.bincount(node_of, minlength=len(feature))
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            has = counts > 0
            pos = starts[has] + (self.tau * (counts[has] - 1))
            lo = np.floor(pos).astype(int)
            hi = np.minimum(lo + 1, starts[has] + counts[has] - 1)
            frac = pos - lo
            rs = resid[order]
            vals[has] = rs[lo] * (1 - frac) + rs[hi] * frac
        return Tree(feature, np.array(binv), np.array(left), np.array(right), vals)

    def predict(self, X: np.ndarray, n_trees: int | None = None) -> np.ndarray:
        B = self.binner.transform(np.asarray(X, float))
        f = np.full(len(B), self.base)
        for t in self.trees[: n_trees or len(self.trees)]:
            f += self.learning_rate * t.predict(B)
        return f

    def importance(self) -> np.ndarray:
        """How often each feature is used to split, as a share."""
        p = len(self.binner.edges)
        c = np.zeros(p)
        for t in self.trees:
            f = t.feature[t.feature >= 0]
            c += np.bincount(f, minlength=p)
        return c / max(c.sum(), 1)
