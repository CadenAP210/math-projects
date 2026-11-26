"""The web page's entry points. Each takes and returns plain JSON-friendly values."""

from __future__ import annotations

import json
import time

import numpy as np

from spectral import cheeger as Ch
from spectral import cluster as C
from spectral import eigen as E
from spectral import graph as G
from spectral import pagerank as P
from spectral import ppr as R

_cache: dict = {}


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 2)


def _round(a, digits: int = 5) -> list:
    return np.round(np.asarray(a, float), digits).ravel().tolist()


def _graph(name: str, directed: bool = False):
    key = (name, directed)
    if key not in _cache:
        _cache[key] = G.load(name, directed=directed, largest=not directed)
    return _cache[key]


def warm():
    _graph("karate")
    return {"ok": True}


# ------------------------------------------------------------------------------------------- layout


def _hops(g: G.Graph) -> np.ndarray:
    """All-pairs shortest path lengths by BFS from every vertex. Pairs in different pieces get one more than the
    longest finite distance, so the pieces sit apart without flying off."""
    n = g.n
    d = np.full((n, n), -1.0)
    for s in range(n):
        d[s, s] = 0
        frontier = [s]
        k = 0
        while frontier:
            k += 1
            nxt = []
            for u in frontier:
                for v in g.neighbors(u).tolist():
                    if d[s, v] < 0:
                        d[s, v] = k
                        nxt.append(v)
            frontier = nxt
    far = d.max() + 1 if d.max() > 0 else 1
    d[d < 0] = far
    return d


def force_layout(g: G.Graph, iterations: int = 300, seed: int = 0) -> np.ndarray:
    """Stress majorization (SMACOF): place vertices so that straight-line distances match shortest-path distances,
    weighting each pair by 1/d², which is the Kamada–Kawai energy. Each step is a weighted average (the Guttman
    transform), so the stress never goes up. Starts from classical multidimensional scaling. Scaled into the unit
    square."""
    n = g.n
    if n == 1:
        return np.array([[0.5, 0.5]])
    d = _hops(g)
    w = np.zeros_like(d)
    off = d > 0
    w[off] = d[off] ** -2
    # Classical MDS start: top two eigenvectors of the double-centred squared distances.
    j = np.eye(n) - 1 / n
    b = -0.5 * j @ (d ** 2) @ j
    vals, vecs = np.linalg.eigh(b)
    x = vecs[:, -2:] * np.sqrt(np.maximum(vals[-2:], 1e-9))
    x += 1e-3 * np.random.default_rng(seed).standard_normal(x.shape)
    lw = -w.copy()
    np.fill_diagonal(lw, w.sum(1))
    pinv = np.linalg.pinv(lw)
    for _ in range(iterations):
        dist = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            bz = np.where(dist > 1e-12, -w * d / dist, 0.0)
        np.fill_diagonal(bz, 0)
        np.fill_diagonal(bz, -bz.sum(1))
        new = pinv @ (bz @ x)
        if np.abs(new - x).max() < 1e-6:
            x = new
            break
        x = new
    x -= x.min(0)
    x /= max(x.max(), 1e-12)
    x = 0.04 + 0.92 * x
    x += (1 - x.max(0) - x.min(0)) / 2
    return x


# ------------------------------------------------------------------------------------------- the plate


def _spectrum(g: G.Graph, normalized: bool):
    lap = g.laplacian_dense(normalized=normalized)
    vals, vecs = np.linalg.eigh(lap)
    if normalized:  # report the random-walk form D^(−1/2) v, which is what sweeps and the Fiedler split use
        vecs = vecs / np.sqrt(np.maximum(g.degree, 1))[:, None]
        vecs /= np.linalg.norm(vecs, axis=0)
    # Fix signs: the entry of largest magnitude is positive.
    idx = np.abs(vecs).argmax(0)
    vecs *= np.sign(vecs[idx, np.arange(vecs.shape[1])])
    return vals, vecs


def plate(n: int | None = None, edges=None, normalized: bool = True, name: str = "karate", layout=None):
    """A graph's whole spectrum, for the hero. Either a bundled small graph by name or a drawn one (n, edges)."""
    t0 = time.perf_counter()
    labels = None
    if edges is None:
        g, info = _graph(name)
        labels = info["labels"].tolist()
        if "layout" not in _cache:
            _cache["layout"] = force_layout(g)
        pos = _cache["layout"]
    else:
        e = np.asarray(edges, dtype=int).reshape(-1, 2)
        g = G.Graph(int(n), e[:, 0], e[:, 1])
        pos = np.asarray(layout, float).reshape(-1, 2) if layout is not None else force_layout(g)
    vals, vecs = _spectrum(g, normalized)
    comps = g.components()
    split = None
    if comps.max() == 0 and g.n >= 3:
        members, phi, _ = C.sweep_cut(g, vecs[:, 1])
        split = {"members": members.tolist(), "phi": phi}
    out = {
        "n": g.n, "edges": g.edges().ravel().tolist(), "pos": _round(pos, 4), "values": _round(vals, 6),
        "vectors": _round(vecs.T, 5), "components": int(comps.max() + 1), "split": split, "labels": labels,
        "degree": g.degree.tolist(), "ms": _ms(t0),
    }
    if labels is not None and split is not None:
        lab = np.zeros(g.n, int)
        lab[split["members"]] = 1
        out["accuracy"] = C.matched_accuracy(np.asarray(labels), lab)
        out["wrong"] = np.flatnonzero(lab != np.asarray(labels)).tolist() if out["accuracy"] > 0.5 else []
        if out["wrong"] and len(out["wrong"]) > g.n / 2:
            out["wrong"] = np.flatnonzero(lab == np.asarray(labels)).tolist()
    return out


def relayout(n: int, edges, layout=None, iterations: int = 150):
    e = np.asarray(edges, dtype=int).reshape(-1, 2)
    g = G.Graph(int(n), e[:, 0], e[:, 1])
    return {"pos": _round(force_layout(g, iterations=iterations), 4)}


# ------------------------------------------------------------------------------------------- PageRank


def pagerank(alpha: float = 0.85, dangling: str = "teleport", top: int = 15):
    """PageRank of the Wikipedia link graph: the ranking, the convergence history, and |λ₂(G)| by Arnoldi."""
    t0 = time.perf_counter()
    g, info = _graph("wiki", directed=True)
    key = ("wiki-exact", round(alpha, 4))
    if key not in _cache:
        _cache[key] = P.pagerank(g, alpha=alpha, tol=1e-15, max_iter=20000)[0]
    exact = _cache[key]
    pi, h = P.pagerank(g, alpha=alpha, exact=exact, tol=1e-13, max_iter=20000, dangling=dangling)
    lam = P.second_eigenvalue_arnoldi(g, alpha=alpha, steps=100)
    order = P.ranking(pi)[:top]
    names = info["names"]
    deg = g.in_degree
    return {
        "top": [{"name": str(names[i]), "score": float(pi[i]), "links_in": int(deg[i])} for i in order],
        "error": _round(h["error"], 16), "mass": _round(h["mass"], 8), "iterations": len(h["delta"]),
        "rate": P.measured_rate(h["error"]), "lambda2": abs(lam), "alpha": alpha, "dangling_pages": int((g.out_degree == 0).sum()),
        "ms": _ms(t0),
    }


# ------------------------------------------------------------------------------------------- Lanczos


def lanczos(name: str = "email", steps: int = 80):
    """Ritz values after every Lanczos step, and the true extreme eigenvalues for comparison."""
    t0 = time.perf_counter()
    g, _ = _graph(name)
    _, _, info = E.lanczos(g.normalized_laplacian, g.n, k=6, record=True, max_steps=steps, tol=0)
    key = ("dense-spectrum", name)
    if key not in _cache:
        _cache[key] = np.linalg.eigvalsh(g.laplacian_dense(normalized=True)) if g.n <= 1500 else None
    ev = _cache[key]
    return {"history": [_round(h, 6) for h in info["history"]], "low": _round(ev[:10], 6) if ev is not None else [],
            "high": _round(ev[-6:], 6) if ev is not None else [], "n": g.n, "ms": _ms(t0)}


# ------------------------------------------------------------------------------------------- blogs


def blogs(tau: float = 0.0):
    """The political blogs in the plane of eigenvectors 2 and 3 of the (regularized) normalized Laplacian."""
    t0 = time.perf_counter()
    g, info = _graph("polblogs")
    op, scale = C.regularized_laplacian(g, tau)
    vals, vecs, _ = E.lanczos(op, g.n, k=3, max_steps=400)
    xy = vecs[:, 1:3] * scale[:, None]
    xy *= np.sign(xy[np.abs(xy).argmax(0), [0, 1]])
    y = info["labels"]
    lab = (xy[:, 0] > 0).astype(int)
    return {"xy": _round(xy, 5), "labels": y.tolist(), "split": lab.tolist(), "lambda2": float(vals[1]),
            "accuracy": C.matched_accuracy(y, lab), "smaller": int(min(lab.sum(), g.n - lab.sum())),
            "degree": g.degree.astype(int).tolist(), "ms": _ms(t0)}


def cluster(name: str = "email", method: str = "njw", k: int | None = None, tau: float = 0.0, seed: int = 0):
    t0 = time.perf_counter()
    g, info = _graph(name)
    y = info["labels"]
    k = int(k or len(np.unique(y)))
    rng = np.random.default_rng(seed)
    if method == "njw":
        lab = C.spectral_clustering(g, k, rng=rng, tau=tau)
    elif method == "fiedler":
        lab = C.fiedler_split(g, rng=rng, tau=tau)
    elif method == "newman":
        lab = C.leading_eigenvector(g, rng=rng)
    else:
        lab = C.louvain(g, rng=rng)
    return {"groups": int(lab.max() + 1), "accuracy": C.matched_accuracy(y, lab), "ari": C.adjusted_rand(y, lab),
            "nmi": C.nmi(y, lab), "modularity": C.modularity(g, lab), "ms": _ms(t0)}


# ------------------------------------------------------------------------------------------- Cheeger


def cheeger(kind: str = "er", n: int = 14, seed: int = 0, p: float = 0.3):
    """A random small graph, its λ₂, the best cut by enumeration and the sweep cut."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    for _ in range(200):
        if kind == "er":
            g = G.erdos_renyi(n, p, rng)
        elif kind == "regular":
            g = G.random_regular(n + (n % 2), 3, rng)
        else:
            g, _ = G.stochastic_block([n // 2, n - n // 2], 0.75, 0.06, rng)
        if g.components().max() == 0:
            break
    phi, best = Ch.exact_conductance(g)
    lam, v = C.fiedler(g)
    ev = np.linalg.eigh(g.laplacian_dense(normalized=True))
    lam = float(ev[0][1])
    v = ev[1][:, 1] / np.sqrt(g.degree)
    v *= np.sign(v[np.abs(v).argmax()])
    members, sweep, prof = C.sweep_cut(g, v)
    return {"n": g.n, "edges": g.edges().ravel().tolist(), "pos": _round(force_layout(g, 300, seed), 4),
            "lambda2": lam, "phi": phi, "best": best.tolist(), "sweep": sweep, "sweep_set": members.tolist(),
            "profile": [x if np.isfinite(x) else None for x in prof.tolist()], "order": np.argsort(-v, kind="stable").tolist(),
            "vector": _round(v, 5), "lower": lam / 2, "upper": float(np.sqrt(2 * lam)), "ms": _ms(t0)}


# ------------------------------------------------------------------------------------------- personalized PageRank


def search(query: str, limit: int = 8):
    if "lower" not in _cache:
        _, info = _graph("wiki")
        names = [str(x) for x in info["names"]]
        _cache["lower"] = (names, [x.lower() for x in names])
    names, lower = _cache["lower"]
    q = query.strip().lower()
    if not q:
        return {"names": []}
    starts = [names[i] for i, x in enumerate(lower) if x.startswith(q)]
    contains = [names[i] for i, x in enumerate(lower) if q in x and not x.startswith(q)]
    return {"names": (sorted(starts, key=len) + sorted(contains, key=len))[:limit]}


def neighbourhood(article: str = "Jazz", alpha: float = 0.85, eps: float = 1e-4, size: int = 40):
    """The local cluster around a Wikipedia article, from push, with its work and the subject breakdown."""
    t0 = time.perf_counter()
    g, info = _graph("wiki")
    names = [str(x) for x in info["names"]]
    if article not in names:
        return {"error": f"No article called {article}."}
    s = names.index(article)
    members, phi, prof, pinfo = R.local_cluster(g, s, alpha=alpha, eps=eps, max_size=int(size))
    p, _ = R.ppr_push(g, s, alpha, eps)
    labels, subjects = info["labels"], [str(x) for x in info["label_names"]]
    counts = np.bincount(labels[members][labels[members] >= 0], minlength=len(subjects))
    # For scale: Wikipedia articles link widely, so even a good small set loses most of its links. Random sets of
    # the same size lose nearly all of them.
    rng = np.random.default_rng(s)
    rand = [float(C.conductance(g, rng.choice(g.n, len(members), replace=False))) for _ in range(20)]
    top = np.argsort(-counts)[:4]
    return {
        "article": article, "members": [names[i] for i in members], "scores": _round(p[members] / g.degree[members], 8),
        "phi": phi, "random_phi": float(np.mean(rand)), "work": pinfo["work"], "touched": pinfo["touched"], "edges_total": int(g.m * 2),
        "subjects": [{"name": subjects[i].replace("_", " "), "count": int(counts[i])} for i in top if counts[i]],
        "own_subject": subjects[labels[s]].replace("_", " ") if labels[s] >= 0 else None,
        "ms": _ms(t0),
    }


def karate_ppr(seed: int = 0, alpha: float = 0.85, walks: int = 2000, rng_seed: int = 0):
    """Personalized PageRank on the karate club three ways, for the hero graph."""
    t0 = time.perf_counter()
    g, _ = _graph("karate")
    exact, _ = R.ppr_power(g, seed, alpha=alpha)
    mc, steps = R.ppr_monte_carlo(g, seed, int(walks), alpha=alpha, rng=np.random.default_rng(rng_seed))
    push, info = R.ppr_push(g, seed, alpha=alpha, eps=1e-4, record=True)
    members, phi, _, _ = R.local_cluster(g, seed, alpha=alpha, eps=1e-5)
    return {"exact": _round(exact, 6), "mc": _round(mc, 6), "push": _round(push, 6), "steps": steps,
            "mc_error": float(np.abs(mc - exact).sum()), "push_error": float(np.abs(push - exact).sum()),
            "push_work": info["work"], "order": info["order"][:200], "cluster": members.tolist(), "phi": phi, "ms": _ms(t0)}


def _clean(x):
    """JSON has no NaN or infinity; send them as null."""
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def dispatch(fn: str, args_json: str):
    return json.dumps(_clean(globals()[fn](**json.loads(args_json or "{}"))), allow_nan=False)
