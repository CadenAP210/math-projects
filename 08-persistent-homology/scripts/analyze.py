"""Every number in the README, plus results/*.png and data/web/metrics.json.

    python scripts/analyze.py           # full run, a few minutes
    python scripts/analyze.py --quick   # smaller samples, for checking the script
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from topo import complex as cx  # noqa: E402
from topo import data  # noqa: E402
from topo.bottleneck import bottleneck  # noqa: E402
from topo.complex import from_simplices, pairwise, rips  # noqa: E402
from topo.homology import betti, persistence  # noqa: E402
from topo.mapper import mapper  # noqa: E402
from topo.reference import check_barcode, kruskal_deaths  # noqa: E402

QUICK = "--quick" in sys.argv


def lengths(d):
    L = d[:, 1] - d[:, 0]
    return np.sort(L[np.isfinite(L)])[::-1]


def betti_table():
    print("Betti numbers")
    spaces = [
        ("Circle (7 edges)", cx.circle(7), [1, 1]),
        ("Sphere (octahedron)", cx.sphere(), [1, 0, 1]),
        ("Torus (3×3 grid)", cx.torus(3), [1, 2, 1]),
        ("Klein bottle (4×4)", cx.klein_bottle(4), [1, 2, 1]),
        ("Projective plane (6 vertices)", cx.projective_plane(), [1, 1, 1]),
    ]
    rows = []
    for name, s, want in spaces:
        F = from_simplices(s)
        got = betti(s)
        rows.append({"space": name, "counts": [F.count(k) for k in range(3)], "betti": got, "expected": want})
        print(f"  {name:30s} {got}  expected {want}")
    return rows


def crosscheck():
    print("Cross-checks")
    rng = np.random.default_rng(10)
    n_checked = 0
    for t in range(6 if QUICK else 25):
        X = rng.normal(size=(9, 3)) if t % 2 else rng.uniform(size=(10, 2))
        F = rips(X, 3)
        P = persistence(F, True, 2)
        assert all(check_barcode(F, P, k) for k in (0, 1, 2))
        Q = persistence(F, True, 2, "cohomology")
        assert P.pairs == Q.pairs and P.essential == Q.essential
        n_checked += 1
    mst = 0
    for t in range(10 if QUICK else 50):
        X = rng.normal(size=(60, 2))
        d0 = persistence(rips(X, 1), method="cohomology").diagram(0)
        assert np.allclose(np.sort(d0[np.isfinite(d0[:, 1]), 1]), kruskal_deaths(pairwise(X)))
        mst += 1
    print(f"  {n_checked} filtrations match persistent Betti numbers in H0, H1, H2; {mst} H0 barcodes match Kruskal")
    return {"persistent_betti": n_checked, "kruskal": mst}


def noise_curve():
    print("Noise")
    sigmas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
    trials = 4 if QUICK else 20
    out = {}
    for name, make, n, b1 in [("circle", data.circle, 100, 1), ("figure eight", data.figure_eight, 160, 2)]:
        rows = []
        for s in sigmas:
            ok, gaps, longest, dB, bound = 0, [], [], [], []
            for t in range(trials):
                rng = np.random.default_rng(1000 * t + 7)
                clean = make(n, 0.0, rng)
                X = clean + s * rng.normal(size=clean.shape)
                L = lengths(persistence(rips(X, 2, max_radius=2.5), True, 1, "cohomology").diagram(1))
                L = np.r_[L, np.zeros(b1 + 1)]
                signal, noise = L[b1 - 1], L[b1]
                ok += signal > 2 * noise
                gaps.append(signal - noise)
                longest.append(L[0])
                if t < (2 if QUICK else 5):
                    a = persistence(rips(clean, 2, max_radius=2.5), True, 1, "cohomology").diagram(1)
                    b = persistence(rips(X, 2, max_radius=2.5), True, 1, "cohomology").diagram(1)
                    dB.append(bottleneck(a, b))
                    bound.append(np.abs(pairwise(clean) - pairwise(X)).max())
            rows.append({"sigma": s, "detected": ok / trials, "gap": float(np.mean(gaps)),
                         "longest": float(np.mean(longest)), "bottleneck": float(np.mean(dB)),
                         "bound": float(np.mean(bound)), "bottleneck_le_bound": bool(all(a <= b + 1e-12 for a, b in zip(dB, bound)))})
            print(f"  {name:12s} σ={s:.2f}: found {ok}/{trials}, gap {np.mean(gaps):.3f}, d_B {np.mean(dB):.3f} ≤ {np.mean(bound):.3f}")
        out[name] = rows
    return out


def runtime():
    print("Runtime")
    ns = [50, 100, 200, 300] if QUICK else [50, 100, 200, 300, 400, 600, 800]
    rows = []
    for n in ns:
        X = data.circle(n, 0.05, np.random.default_rng(0))
        t = time.perf_counter()
        F = rips(X, 2, max_radius=0.8)
        tr = time.perf_counter() - t
        row = {"n": n, "simplices": len(F), "rips": tr}
        ref = None
        for key, method, cl in [("plain", "homology", False), ("clearing", "homology", True), ("cohomology", "cohomology", True)]:
            if key == "plain" and n > 400:
                row[key] = None
                continue
            t = time.perf_counter()
            P = persistence(F, cl, 1, method)
            row[key] = time.perf_counter() - t
            row[key + "_additions"] = P.additions
            if ref is None:
                ref = P.pairs
            assert P.pairs == ref
        rows.append(row)
        print(f"  n={n:4d} {len(F):>9,} simplices  rips {tr:.2f}s  "
              + "  ".join(f"{k} {row[k]:.2f}s/{row[k + '_additions']:,}" for k in ("plain", "clearing", "cohomology") if row[k] is not None))
    return rows


def lorenz():
    print("Lorenz")
    L = data.lorenz(8000 if QUICK else 20000, 0.01)
    x = L[::4, 0]
    E = data.delay_embed(x, 3, 4)  # τ = 0.16 time units
    out = {}
    for name, cloud in [("attractor", L[::4]), ("delay embedding of x", E)]:
        P = cloud[data.maxmin(cloud, 250)]
        diam = pairwise(P).max()
        d = persistence(rips(P, 2, max_radius=0.45 * diam), True, 1, "cohomology").diagram(1)
        Ls = lengths(d)
        out[name] = {"diameter": float(diam), "top": (Ls[:6] / diam).tolist(), "diagram": d.tolist(),
                     "points": P.tolist()}
        print(f"  {name:22s} longest H1 bars / diameter: {np.round(Ls[:4] / diam, 3)}")
    sweep = []
    for tau in (1, 2, 3, 4, 6, 8, 12):
        E = data.delay_embed(x, 3, tau)
        P = E[data.maxmin(E, 200)]
        diam = pairwise(P).max()
        Ls = lengths(persistence(rips(P, 2, max_radius=0.45 * diam), True, 1, "cohomology").diagram(1)) / diam
        sweep.append({"tau": tau, "top": Ls[:4].tolist(), "separation": float(Ls[1] / Ls[2])})
        print(f"  τ = {tau:2d} steps ({0.04 * tau:.2f} time units): bars {np.round(Ls[:3], 3)}, 2nd/3rd = {Ls[1] / Ls[2]:.2f}")
    out["tau_sweep"] = sweep
    G = {k: mapper(L[::8], L[::8, 2], k).cycles() for k in (8, 10, 12, 14, 16)}
    out["mapper_cycles_by_intervals"] = G
    print(f"  Mapper loops (lens z) by interval count: {G}")
    return out


def mnist():
    print("MNIST")
    imgs, labels = data.mnist()
    per = 20 if QUICK else 200
    table = []
    samples = {}
    for dgt in range(10):
        idx = np.nonzero(labels == dgt)[0][:per]
        counts = [data.count_loops(data.ink(imgs[i])) for i in idx]
        table.append(np.bincount(np.minimum(counts, 3), minlength=4).tolist())
        samples[dgt] = [{"pixels": data.ink(imgs[i]).astype(int).tolist(), "loops": c} for i, c in zip(idx[:12], counts[:12])]
        print(f"  {dgt}: loops 0/1/2/3+ = {table[-1]}")
    return {"per_digit": per, "table": table, "samples": samples}


def mapper_check():
    print("Mapper")
    seeds = 5 if QUICK else 20
    res = {"circle": 0, "eight_y": 0, "eight_x": 0, "seeds": seeds}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        X = data.circle(300, 0.03, rng)
        res["circle"] += mapper(X, X[:, 0], 8).cycles() == 1
        Y = data.figure_eight(400, 0.02, rng)
        res["eight_y"] += mapper(Y, Y[:, 1], 10).cycles() == 2
        res["eight_x"] += mapper(Y, Y[:, 0], 10).cycles() == 2
    print(f"  {res}")
    return res


def plots(M):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, blot, loop, seal, rule = "#221a14", "#3b3027", "#0c6668", "#ad2a20", "#c3c0b8"
    accent, signal = seal, loop
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": rule, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
    out = ROOT / "results"

    # the explanatory figure: points, spreading drops, the loop while it lives, and the barcode
    rng = np.random.default_rng(3)
    X = data.circle(24, 0.08, rng)
    F = rips(X, 2)
    P = persistence(F, True, 1, cycles=True)
    scales = [0.3, 1.1, 1.9]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
    D = pairwise(X)
    for ax, r in zip(axes[:3], scales):
        for p in X:
            ax.add_patch(plt.Circle(p, r / 2, color=blot, alpha=0.08, lw=0))
        for i in range(len(X)):
            for j in range(i + 1, len(X)):
                if D[i, j] <= r:
                    ax.plot(*X[[i, j]].T, color=blot, lw=0.4, alpha=0.35)
        for b, d in P.pairs:
            if F.dims[b] == 1 and F.values[b] <= r < F.values[d] and F.values[d] - F.values[b] > 0.3:
                for e in P.cycle(d):
                    ax.plot(*X[list(F.simplices[e])].T, color=loop, lw=2.2)
        ax.plot(*X.T, "o", color=ink, ms=3)
        ax.set_aspect("equal")
        ax.set_xlim(-2.1, 2.1)
        ax.set_ylim(-2.1, 2.1)
        ax.axis("off")
        ax.set_title(f"r = {r}", color=ink)
    ax = axes[3]
    y = 0
    for k, col, lw in [(1, loop, 3), (0, rule, 1.2)]:
        for b, d in P.diagram(k):
            ax.plot([b, min(d, 2.2)], [y, y], color=col, lw=lw)
            y += 1
    for r in scales:
        ax.axvline(r, color=seal, lw=1, alpha=0.7)
    ax.set_xlabel("scale r")
    ax.set_yticks([])
    ax.set_title("Loop (green) and pieces (grey)", color=ink)
    fig.tight_layout()
    fig.savefig(out / "filtration.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, col in [("circle", signal), ("figure eight", accent)]:
        rows = M["noise"][name]
        s = [r["sigma"] for r in rows]
        axes[0].plot(s, [r["detected"] for r in rows], "o-", color=col, label=name)
        axes[1].plot(s, [r["bottleneck"] for r in rows], "o-", color=col, label=f"{name}: d_B")
        axes[1].plot(s, [r["bound"] for r in rows], "--", color=col, alpha=0.6, label=f"{name}: max |ΔD|")
    axes[0].set_xlabel("noise σ")
    axes[0].set_ylabel("loops found correctly")
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("noise σ")
    axes[1].set_ylabel("bottleneck distance to the clean diagram")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "noise.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    rows = M["runtime"]
    for key, col, label in [("plain", rule, "homology"), ("clearing", ink, "homology + clearing"),
                            ("cohomology", accent, "cohomology + clearing")]:
        pts = [(r["simplices"], r[key]) for r in rows if r[key] is not None]
        ax.loglog(*zip(*pts), "o-", color=col, label=label)
    ax.set_xlabel("simplices in the filtration")
    ax.set_ylabel("seconds (CPython)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "runtime.png", dpi=150)
    plt.close(fig)


def main():
    M = {
        "betti": betti_table(),
        "crosscheck": crosscheck(),
        "noise": noise_curve(),
        "runtime": runtime(),
        "lorenz": lorenz(),
        "mnist": mnist(),
        "mapper": mapper_check(),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    slim = json.loads(json.dumps(M))
    for k in ("attractor", "delay embedding of x"):
        slim["lorenz"][k].pop("points")
        slim["lorenz"][k].pop("diagram")
    slim["mnist"].pop("samples")
    (ROOT / "results" / "metrics.json").write_text(json.dumps(slim, indent=1))
    web = ROOT / "data" / "web"
    web.mkdir(parents=True, exist_ok=True)
    (web / "metrics.json").write_text(json.dumps(M, separators=(",", ":")))
    plots(M)
    print("wrote results/ and data/web/metrics.json")


if __name__ == "__main__":
    main()
