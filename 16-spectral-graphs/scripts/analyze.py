"""Every number in the README: PageRank convergence, eigensolvers against eigsh, clustering accuracy, Cheeger bounds,
and personalized PageRank. Writes results/*.png, results/metrics.json and data/web/metrics.json.

    python3 scripts/analyze.py [--quick]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from spectral import cheeger as Ch  # noqa: E402
from spectral import cluster as C  # noqa: E402
from spectral import eigen as E  # noqa: E402
from spectral import graph as G  # noqa: E402
from spectral import pagerank as P  # noqa: E402
from spectral import ppr as R  # noqa: E402

QUICK = "--quick" in sys.argv
NAMES = ["karate", "email", "polblogs", "wiki"]
INK, RED, TEAL, GOLD, GREY = "#22252a", "#c8553d", "#2a7f86", "#b8893a", "#8a8f96"


def timed(f, *a, repeat=3, **k):
    best = np.inf
    for _ in range(repeat):
        t = time.perf_counter()
        out = f(*a, **k)
        best = min(best, time.perf_counter() - t)
    return out, best


def datasets():
    out = {}
    for name in NAMES:
        d, _ = G.load(name, directed=name != "karate", largest=False)
        u, info = G.load(name)
        out[name] = {"nodes": d.n, "links": d.m, "dangling": int((d.out_degree == 0).sum()) if d.directed else 0,
                     "lcc_nodes": u.n, "lcc_edges": u.m, "groups": int(len(np.unique(info["labels"][info["labels"] >= 0])))}
    return out


def pagerank_section():
    out = {"graphs": {}, "curves": {}}
    for name in NAMES:
        g, info = G.load(name, directed=name != "karate", largest=False)
        exact = P.pagerank(g, tol=1e-15, max_iter=5000)[0]
        (pi, h), secs = timed(P.pagerank, g, exact=exact, tol=1e-13)
        lam_dense = P.second_eigenvalue(g) if g.n <= 2000 else None
        lam = P.second_eigenvalue_arnoldi(g)
        classes = P.closed_classes(g)
        leak, hl = P.pagerank(g, dangling="leak")
        top = P.ranking(pi)[:10]
        out["graphs"][name] = {
            "iterations": len(h["delta"]), "seconds": secs, "measured_rate": P.measured_rate(h["error"]),
            "lambda2": abs(lam), "lambda2_value": [lam.real, lam.imag], "lambda2_dense": lam_dense,
            "closed_classes": [{"size": c["size"], "period": c["period"]} for c in classes],
            "predicts_alpha": P.predicts_alpha(classes), "leak_mass": hl["mass"][-1],
            "leak_renormalized_diff": float(np.abs(leak - pi).sum()),
            "top": [str(info["names"][i]) if "names" in info else int(i) for i in top],
            "top_scores": pi[top].tolist(),
        }
        out["curves"][name] = h["error"]
        if name == "polblogs":
            out["graphs"][name]["closed_members"] = [str(info["names"][i]) for c in classes for i in c["members"]]
    # The rate as α changes, on Wikipedia: measured, |λ₂| from Arnoldi, and α itself.
    g, _ = G.load("wiki", directed=True, largest=False)
    sweep = []
    for a in ([0.5, 0.85, 0.99] if QUICK else [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]):
        exact = P.pagerank(g, alpha=a, tol=1e-15, max_iter=20000)[0]
        _, h = P.pagerank(g, alpha=a, exact=exact, tol=1e-13, max_iter=20000)
        sweep.append({"alpha": a, "iterations": len(h["delta"]), "measured": P.measured_rate(h["error"]),
                      "lambda2": abs(P.second_eigenvalue_arnoldi(g, alpha=a, steps=160))})
    out["alpha_sweep"] = sweep
    return out


def eigen_section():
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    rows = {}
    for name in NAMES:
        g, _ = G.load(name)
        a = sp.csr_matrix((g.data, (g.rows, g.indices)), shape=(g.n, g.n))
        s = sp.diags(1 / np.sqrt(g.degree))
        lap = (sp.eye(g.n) - s @ a @ s).tocsc()
        ref, t_ref = timed(lambda: np.sort(sla.eigsh(lap, k=6, sigma=-1e-3)[0]))
        (vals, _, info), t_l = timed(E.lanczos, g.normalized_laplacian, g.n, k=6)
        (inv, _, iinfo), t_i = timed(E.inverse_iteration, g.normalized_laplacian, g.n, 5, np.sqrt(g.degree), repeat=1)
        rows[name] = {"n": g.n, "eigsh": ref.tolist(), "eigsh_seconds": t_ref, "lanczos_diff": float(np.abs(vals - ref).max()),
                      "lanczos_steps": info["steps"], "lanczos_seconds": t_l, "inverse_diff": float(np.abs(inv - ref[1:]).max()),
                      "inverse_sweeps": iinfo["sweeps"], "inverse_matvecs": iinfo["matvecs"], "inverse_seconds": t_i}
    g, _ = G.load("email")
    _, _, info = E.lanczos(g.normalized_laplacian, g.n, k=6, record=True, max_steps=90, tol=0)
    ev = np.sort(np.linalg.eigvalsh(g.laplacian_dense(normalized=True)))
    return {"graphs": rows, "ritz": [h.tolist() for h in info["history"]], "true_low": ev[:12].tolist(),
            "true_high": ev[-6:].tolist()}


def clustering_section():
    rng = np.random.default_rng(0)
    table = {}
    for name in ["karate", "polblogs", "email"]:
        g, info = G.load(name)
        y = info["labels"]
        k = len(np.unique(y))
        methods = {
            "Fiedler sign": C.fiedler_split(g),
            "Fiedler sweep": C.fiedler_split(g, sweep=True),
            "Fiedler sign, τ = 1": C.fiedler_split(g, tau=1.0),
            f"NJW, k = {k}": C.spectral_clustering(g, k, rng=rng),
            f"NJW, k = {k}, τ = 1": C.spectral_clustering(g, k, rng=rng, tau=1.0),
            "Newman eigenvector": C.leading_eigenvector(g),
            "Louvain": C.louvain(g, rng=rng),
            "Known groups": y,
        }
        table[name] = {m: {"groups": int(l.max() + 1), "accuracy": C.matched_accuracy(y, l), "ari": C.adjusted_rand(y, l),
                           "nmi": C.nmi(y, l), "modularity": C.modularity(g, l)} for m, l in methods.items()}
    g, info = G.load("polblogs")
    y = info["labels"]
    taus = []
    for tau in [0, 0.1, 0.25, 0.5, 1, 2, 5, 10, round(float(g.degree.mean()), 1), 50]:
        lam, v = C.fiedler(g, tau=tau)
        lab = (v > 0).astype(int)
        taus.append({"tau": tau, "lambda2": lam, "accuracy": C.matched_accuracy(y, lab), "smaller": int(min(lab.sum(), g.n - lab.sum()))})
    return {"table": table, "tau_sweep": taus}


def cheeger_section():
    rng = np.random.default_rng(0)
    pts = []
    makers = {
        "Erdős–Rényi": lambda n: G.erdos_renyi(n, float(rng.uniform(0.15, 0.6)), rng),
        "random 3-regular": lambda n: G.random_regular(n if n % 2 == 0 else n + 1, 3, rng),
        "two blocks": lambda n: G.stochastic_block([n // 2, n - n // 2], float(rng.uniform(0.5, 0.9)), float(rng.uniform(0.02, 0.15)), rng)[0],
    }
    per = 30 if QUICK else 120
    for fam, make in makers.items():
        made = 0
        while made < per:
            g = make(int(rng.integers(10, 19)))
            if g.components().max() > 0:
                continue
            r = Ch.check(g)
            r["family"] = fam
            pts.append(r)
            made += 1
    named = {"path 16": G.path(16), "cycle 16": G.cycle(16), "complete 16": G.complete(16), "barbell 8 + 8": G.barbell(8),
             "grid 4 × 5": G.grid(4, 5), "hypercube 4": G.hypercube(4), "star 16": G.Graph(16, np.zeros(15, int), np.arange(1, 16))}
    special = {k: Ch.check(g) for k, g in named.items()}
    # Larger graphs: no exact φ, but the sweep must land under √(2λ₂).
    big = []
    for name in NAMES:
        g, _ = G.load(name)
        r = Ch.check(g, exact=False)
        big.append({"name": name, **{k: r[k] for k in ("lambda2", "sweep", "lower", "upper")}})
    return {"random": pts, "named": special, "datasets": big,
            "all_hold": all(p["holds"] for p in pts) and all(s["holds"] for s in special.values()),
            "sweep_optimal": float(np.mean([np.isclose(p["sweep"], p["phi"]) for p in pts])),
            "worst_sweep_ratio": float(max(p["sweep"] / p["phi"] for p in pts))}


def ppr_section():
    g, info = G.load("email")
    s = int(np.argmax(g.degree))
    exact, _ = R.ppr_power(g, s)
    push = []
    for eps in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
        (p, inf), secs = timed(R.ppr_push, g, s, eps=eps)
        err = exact - p
        push.append({"eps": eps, "l1": float(np.abs(err).sum()), "work": inf["work"], "bound": 1 / (0.15 * eps),
                     "touched": inf["touched"], "seconds": secs,
                     "within": bool(np.all(err >= -1e-12) and np.all(err <= eps * g.degree + 1e-12))})
    rng = np.random.default_rng(0)
    mc = []
    for walks in [100, 1000, 10000, 100000, 1000000]:
        reps = [R.ppr_monte_carlo(g, s, walks, rng=rng) for _ in range(5 if walks < 1e6 else 2)]
        mc.append({"walks": walks, "l1": float(np.mean([np.abs(e - exact).sum() for e, _ in reps])),
                   "work": float(np.mean([w for _, w in reps]))})
    _, its = R.ppr_power(g, s)
    power = {"iterations": its, "work": its * 2 * g.m}
    # Local clusters on the blogs and on Wikipedia.
    b, binfo = G.load("polblogs")
    y = binfo["labels"]
    rng = np.random.default_rng(1)
    shares, phis, sizes = [], [], []
    for seed in rng.choice(b.n, 100 if not QUICK else 20, replace=False):
        m, phi, _, _ = R.local_cluster(b, seed, eps=1e-5)
        shares.append(float(np.mean(y[m] == y[seed])))
        phis.append(phi)
        sizes.append(len(m))
    w, winfo = G.load("wiki")
    wy, names = winfo["labels"], winfo["names"]
    same, base = [], []
    for seed in rng.choice(w.n, 100 if not QUICK else 20, replace=False):
        m, _, _, _ = R.local_cluster(w, seed, eps=1e-4, max_size=40)
        same.append(float(np.mean(wy[m] == wy[seed])))
        base.append(float(np.mean(wy == wy[seed])))
    idx = {n: i for i, n in enumerate(names)}
    examples = {}
    for art in ["Jazz", "Volcano", "Penguin", "Isaac Newton", "Chess"]:
        m, phi, _, inf = R.local_cluster(w, idx[art], eps=1e-4, max_size=40)
        examples[art] = {"members": [str(names[i]) for i in m[:15]], "size": len(m), "phi": phi, "work": inf["work"],
                         "touched": inf["touched"]}
    return {"push": push, "monte_carlo": mc, "power": power, "seed_degree": float(g.degree[s]),
            "blogs": {"median_share": float(np.median(shares)), "mean_share": float(np.mean(shares)),
                      "median_phi": float(np.median(phis)), "median_size": float(np.median(sizes))},
            "wiki": {"same_subject": float(np.mean(same)), "base_rate": float(np.mean(base)), "examples": examples,
                     "entries": int(2 * w.m)}}


# ------------------------------------------------------------------------------------------- plots


def plot_pagerank(m):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cols = {"karate": GOLD, "email": TEAL, "polblogs": RED, "wiki": INK}
    for name, curve in m["curves"].items():
        e = np.array(curve)
        k = np.arange(1, len(e) + 1)
        lam = m["graphs"][name]["lambda2"]
        ax[0].semilogy(k, e, color=cols[name], lw=1.8, label=f"{name}: |λ₂| = {lam:.3f}")
        ax[0].semilogy(k, e[5] * lam ** (k - 6), color=cols[name], lw=0.8, ls="--")
    k = np.arange(1, 160)
    ax[0].semilogy(k, 2 * 0.85 ** k, color=GREY, lw=1, ls=":", label="bound 2·αᵏ")
    ax[0].set_ylim(1e-14, 3)
    ax[0].set_xlabel("iteration")
    ax[0].set_ylabel("‖xₖ − π‖₁")
    ax[0].legend(fontsize=8, frameon=False)
    ax[0].set_title("Error against iteration (dashed: slope |λ₂|)", fontsize=10)
    s = m["alpha_sweep"]
    a = [r["alpha"] for r in s]
    ax[1].plot(a, a, color=GREY, ls=":", label="α")
    ax[1].plot(a, [r["lambda2"] for r in s], color=INK, marker="o", ms=4, label="|λ₂(G)| (Arnoldi)")
    ax[1].plot(a, [r["measured"] for r in s], color=RED, marker="x", ls="none", ms=7, label="measured rate")
    ax[1].set_xlabel("damping α")
    ax[1].set_ylabel("rate per iteration")
    ax[1].legend(fontsize=8, frameon=False)
    ax[1].set_title("Wikipedia: the rate follows α·λ₂(S)", fontsize=10)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "pagerank.png", dpi=150)
    plt.close(fig)


def plot_lanczos(m):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for j, h in enumerate(m["ritz"], start=1):
        ax.plot(np.full(len(h), j), h, ".", color=INK, ms=2)
    for v in m["true_low"][:8] + m["true_high"]:
        ax.axhline(v, color=TEAL, lw=0.5, alpha=0.6)
    ax.set_xlabel("Lanczos step")
    ax.set_ylabel("Ritz values")
    ax.set_title("Email network: Ritz values settle on the extreme eigenvalues first", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "lanczos.png", dpi=150)
    plt.close(fig)


def plot_cheeger(m):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    lam = np.linspace(0, 1.6, 200)
    ax.plot(lam, lam / 2, color=GREY, ls="--", label="λ₂ / 2")
    ax.plot(lam, np.sqrt(2 * lam), color=GREY, ls=":", label="√(2λ₂)")
    cols = {"Erdős–Rényi": TEAL, "random 3-regular": GOLD, "two blocks": RED}
    for fam, c in cols.items():
        p = [r for r in m["random"] if r["family"] == fam]
        ax.scatter([r["lambda2"] for r in p], [r["phi"] for r in p], s=10, color=c, label=fam, alpha=0.8)
    for name, r in m["named"].items():
        ax.scatter(r["lambda2"], r["phi"], s=28, marker="s", color=INK)
        ax.annotate(name, (r["lambda2"], r["phi"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.set_xlim(0, 1.3)
    ax.set_ylim(0, 1)
    ax.set_xlabel("λ₂ of the normalized Laplacian")
    ax.set_ylabel("conductance φ(G), by enumeration")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "cheeger.png", dpi=150)
    plt.close(fig)


def plot_ppr(m):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.loglog([r["work"] for r in m["push"]], [r["l1"] for r in m["push"]], "o-", color=TEAL, label="push (work = Σ degrees pushed)")
    ax.loglog([r["work"] for r in m["monte_carlo"]], [r["l1"] for r in m["monte_carlo"]], "s-", color=RED, label="Monte Carlo (work = walk steps)")
    w = np.array([r["work"] for r in m["monte_carlo"]])
    ax.loglog(w, m["monte_carlo"][0]["l1"] * np.sqrt(w[0] / w), color=RED, lw=0.7, ls=":", label="slope −½")
    ax.set_xlabel("work")
    ax.set_ylabel("‖estimate − p‖₁")
    ax.set_title("Personalized PageRank on the email network", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "ppr.png", dpi=150)
    plt.close(fig)


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    t0 = time.time()
    m = {"datasets": datasets()}
    print("datasets", m["datasets"])
    m["pagerank"] = pagerank_section()
    print("pagerank", {k: (v["iterations"], round(v["measured_rate"], 4), round(v["lambda2"], 4)) for k, v in m["pagerank"]["graphs"].items()})
    m["eigen"] = eigen_section()
    print("eigen", {k: (v["lanczos_steps"], v["lanczos_diff"], v["inverse_matvecs"]) for k, v in m["eigen"]["graphs"].items()})
    m["clustering"] = clustering_section()
    for name, t in m["clustering"]["table"].items():
        for meth, r in t.items():
            print(f"  {name:9s} {meth:22s} {r['groups']:3d} acc {r['accuracy']:.3f} ari {r['ari']:.3f} nmi {r['nmi']:.3f} Q {r['modularity']:.3f}")
    m["cheeger"] = cheeger_section()
    print("cheeger holds", m["cheeger"]["all_hold"], "sweep optimal", m["cheeger"]["sweep_optimal"], m["cheeger"]["worst_sweep_ratio"])
    m["ppr"] = ppr_section()
    print("ppr", m["ppr"]["blogs"], m["ppr"]["wiki"]["same_subject"], m["ppr"]["wiki"]["base_rate"])
    plot_pagerank(m["pagerank"])
    plot_lanczos(m["eigen"])
    plot_cheeger(m["cheeger"])
    plot_ppr(m["ppr"])
    m["seconds"] = time.time() - t0

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, float) and not np.isfinite(o):
            return None
        return o

    m = clean(m)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    web = {k: m[k] for k in ("datasets", "clustering", "ppr")}
    web["pagerank"] = {"graphs": m["pagerank"]["graphs"], "alpha_sweep": m["pagerank"]["alpha_sweep"]}
    web["eigen"] = {"graphs": m["eigen"]["graphs"]}
    web["cheeger"] = {k: m["cheeger"][k] for k in ("named", "datasets", "all_hold", "sweep_optimal", "worst_sweep_ratio")}
    web["cheeger"]["random"] = [{k: r[k] for k in ("lambda2", "phi", "sweep", "family")} for r in m["cheeger"]["random"]]
    (ROOT / "data" / "web").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "web" / "metrics.json").write_text(json.dumps(web, ensure_ascii=False))
    print(f"done in {m['seconds']:.0f} s")


if __name__ == "__main__":
    main()
