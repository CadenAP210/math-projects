"""Every number in the README. Writes results/metrics.json, data/web/metrics.json and the plots in results/.

    python3 scripts/analyze.py           # about a minute
    python3 scripts/analyze.py --quick   # smaller sizes, a few seconds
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
from scipy.spatial import ConvexHull, Voronoi  # noqa: E402
from scipy.spatial import Delaunay as ScipyDelaunay  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from geom import predicates as P  # noqa: E402
from geom import sampling as S  # noqa: E402
from geom.delaunay import Delaunay, GeometryError, empty_circle_violations  # noqa: E402
from geom.hull import contains_all, convex_hull, is_convex_polygon  # noqa: E402
from geom.terrain import GreedyMesh, grid_mesh, load_terrain  # noqa: E402
from geom.voronoi import circumcenters  # noqa: E402

QUICK = "--quick" in sys.argv
U = 2.0**-53
INK, GLASS, LEAD, GOLD = "#1d2733", "#2f6f8f", "#4a4f55", "#c08a2b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def timed(f, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


# ----------------------------------------------------------------------------------------------- predicates


def predicates_section():
    size = 128 if QUICK else 256
    f, e = P.kettner_grid(size), P.kettner_grid(size, exact=True)
    out = {
        "grid": size,
        "wrong": int((f != e).sum()),
        "opposite_sign": int(((f * e) < 0).sum()),
        "false_zero": int(((f == 0) & (e != 0)).sum()),
        "missed_zero": int(((f != 0) & (e == 0)).sum()),
    }
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.4))
    cmap = matplotlib.colors.ListedColormap([GLASS, "#e9e4d8", GOLD])
    for a, g, title in ((ax[0], f, "floating point"), (ax[1], e, "exact")):
        a.imshow(g, cmap=cmap, vmin=-1, vmax=1, origin="lower", interpolation="nearest")
        a.set_title(f"orient(p, q, r), {title}")
        a.set_xticks([])
        a.set_yticks([])
    fig.text(0.5, 0.02, "p = (0.5 + i·2⁻⁵³, 0.5 + j·2⁻⁵³), q = (12, 12), r = (24, 24). Gold: left turn, blue: right "
             "turn, pale: collinear.", ha="center", fontsize=8)
    fig.savefig(ROOT / "results" / "predicates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Cost of the filter on random input, and how often it falls back.
    rng = np.random.default_rng(0)
    v = rng.random((20000, 8)).tolist()
    tf, _ = timed(lambda: [P.incircle_float(*r) for r in v])
    P.reset_stats()
    tfil, _ = timed(lambda: [P.incircle(*r) for r in v], repeat=1)
    fall = P.stats["incircle_exact"]
    tex, _ = timed(lambda: [P.incircle_exact(*r) for r in v[:4000]], repeat=1)
    out["incircle_ns"] = {"float": 1e9 * tf / len(v), "filtered": 1e9 * tfil / len(v),
                          "exact": 1e9 * tex / 4000, "fallbacks": fall, "calls": len(v)}
    return out


def families(kind, rng):
    if kind == "line":
        t = 0.5 + rng.integers(0, 64, size=40) * U * 8
        p = np.c_[t, t + rng.integers(-2, 3, size=40) * U]
        return np.vstack([p, [[0.4, 0.6], [0.6, 0.4], [0.2, 0.1]]])
    if kind == "circle":
        th = rng.random(60) * 2 * np.pi
        return np.c_[np.cos(th), np.sin(th)] + 0.5
    g = np.array([[i, j] for i in range(8) for j in range(8)], float) * 1e-3 + 0.5
    return g + rng.integers(-1, 2, size=g.shape) * U


def failure_section():
    trials = 50 if QUICK else 200
    out = {}
    for kind in ("line", "circle", "grid"):
        res = {}
        for exact in (False, True):
            r = {"crashed": 0, "overlapping": 0, "not_delaunay": 0, "correct": 0}
            for s in range(trials):
                p = families(kind, np.random.default_rng(s))
                try:
                    dt = Delaunay(p, exact=exact, seed=s)
                except (GeometryError, KeyError, IndexError, ValueError):
                    r["crashed"] += 1
                    continue
                if dt.check():
                    r["overlapping"] += 1
                elif empty_circle_violations(p, dt.triangles):
                    r["not_delaunay"] += 1
                else:
                    r["correct"] += 1
            res["exact" if exact else "float"] = r
        out[kind] = res
    # The hull, same story.
    misses = nonconvex = 0
    for s in range(trials):
        rng = np.random.default_rng(s)
        t = 0.5 + rng.integers(0, 64, size=30) * U * 8
        p = np.vstack([np.c_[t, t + rng.integers(-3, 4, size=30) * U], [[24.0, 24.0], [12.0, 12.0]]])
        h = convex_hull(p, exact=False)
        misses += not contains_all(p, h)
        nonconvex += not is_convex_polygon(p, h)
        assert contains_all(p, convex_hull(p)) and is_convex_polygon(p, convex_hull(p))
    out["hull"] = {"trials": trials, "float_misses_points": misses, "float_not_convex": nonconvex, "exact_bad": 0}
    out["trials"] = trials
    return out


# ----------------------------------------------------------------------------------------------- correctness


def properties_section():
    """The property test from tests/, on more inputs, with timing."""
    from tests.test_delaunay import random_input

    count = 1000 if QUICK else 10000
    rng = np.random.default_rng(7)
    t = time.perf_counter()
    points = 0
    for k in range(count):
        p = random_input(rng, k)
        points += len(p)
        dt = Delaunay(p, seed=k)
        assert dt.check() == []
        V, E, F = dt.euler()
        assert V - E + F == 2
        assert empty_circle_violations(p, dt.triangles) == 0
    return {"inputs": count, "points": points, "seconds": time.perf_counter() - t}


def scipy_section():
    sizes = [1000, 10000] if QUICK else [1000, 10000, 100000]
    rows = []
    rng = np.random.default_rng(1)
    for n in sizes:
        p = rng.random((n, 2))
        t_ours, dt = timed(lambda: Delaunay(p), repeat=1 if n >= 100000 else 3)
        P.reset_stats()
        dt = Delaunay(p)  # once more, to count predicate calls for a single build
        t_scipy, sd = timed(lambda: ScipyDelaunay(p))
        same = {tuple(sorted(r)) for r in dt.triangles.tolist()} == {tuple(sorted(r)) for r in sd.simplices.tolist()}
        th, _ = timed(lambda: convex_hull(p))
        ths, hs = timed(lambda: ConvexHull(p))
        rows.append({
            "n": n, "ours_s": t_ours, "scipy_s": t_scipy, "same_triangles": same,
            "hull_s": th, "hull_scipy_s": ths, "same_hull": set(convex_hull(p)) == set(hs.vertices),
            "walk_steps_per_point": dt.walk_steps / n,
            "exact_fallbacks": P.stats["orient_exact"] + P.stats["incircle_exact"],
            "predicate_calls": P.stats["orient"] + P.stats["incircle"],
        })
        # Voronoi vertices agree with Qhull's.
        if n == sizes[0]:
            cc = circumcenters(p, dt.triangles)
            ref = Voronoi(p).vertices
            a = np.array(sorted(map(tuple, np.round(cc, 9))))
            b = np.array(sorted(map(tuple, np.round(ref, 9))))
            rows[-1]["voronoi_max_diff"] = float(np.abs(a - b).max())
    # Degenerate input: a 300 × 300 integer grid, where every little square is cocircular.
    g = np.array([[i, j] for i in range(120 if QUICK else 300) for j in range(120 if QUICK else 300)], float)
    P.reset_stats()
    tg, dg = timed(lambda: Delaunay(g), repeat=1)
    grid = {"n": len(g), "seconds": tg, "valid": dg.check() == [] and dg.locally_delaunay(),
            "exact_fallbacks": P.stats["orient_exact"] + P.stats["incircle_exact"],
            "predicate_calls": P.stats["orient"] + P.stats["incircle"]}
    return {"random": rows, "grid": grid}


# ----------------------------------------------------------------------------------------------- sampling


def sampling_section():
    n = 1024
    rng = np.random.default_rng(3)
    sets = {
        "white": S.white(n, rng),
        "jittered": S.jittered(n, rng),
        "poisson_disk": S.poisson_disk(n, rng),
    }
    w = S.white(n, np.random.default_rng(4))
    lloyd_pts, energies = S.lloyd(w, 10 if QUICK else 50, record=True)
    sets["lloyd"] = lloyd_pts
    out = {"n": n, "sets": {}}
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    colors = {"white": LEAD, "jittered": "#8a8f96", "poisson_disk": GOLD, "lloyd": GLASS}
    for name, p in sets.items():
        r, prof = S.radial_spectrum(p, 48)
        out["sets"][name] = {"count": len(p), "normalized_min_distance": S.normalized_min_distance(p),
                             "low_frequency_power": float(prof[:8].mean()), "spectrum": prof.tolist()}
        ax[0].plot(r, prof, color=colors[name], lw=1.3, label=name.replace("_", "-"))
    ax[0].axhline(1, color="#bbb", lw=0.6)
    ax[0].set_xlabel("frequency |k|")
    ax[0].set_ylabel("radially averaged power")
    ax[0].legend(frameon=False)
    hexe = 5 / (18 * np.sqrt(3)) / n
    ax[1].semilogy(np.arange(1, len(energies) + 1), np.array(energies) / hexe - 1, color=GLASS)
    ax[1].set_xlabel("Lloyd iteration")
    ax[1].set_ylabel("energy / hexagonal optimum − 1")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "sampling.png", dpi=150)
    plt.close(fig)
    out["energy_ratio"] = [float(e / hexe) for e in energies]
    return out


# ----------------------------------------------------------------------------------------------- terrain


def terrain_section():
    z, metres = load_terrain()
    counts = [50, 100, 200, 500, 1000, 2000] + ([] if QUICK else [5000])
    g = GreedyMesh(z)
    rows = []
    t0 = time.perf_counter()
    for c in counts:
        g.run(c)
        grid = grid_mesh(z, c)
        rows.append({"vertices": c, "seconds": time.perf_counter() - t0, "greedy_rms": g.rms_error(),
                     "greedy_max": float(np.abs(g.surface() - z).max()), "grid_vertices": len(grid.dt.x),
                     "grid_rms": grid.rms_error(), "grid_max": float(np.abs(grid.surface() - z).max())})
    # Vertices each method needs for a given RMS error.
    targets = [10.0, 5.0]
    need = {}
    for target in targets:
        gg = GreedyMesh(z)
        while gg.rms_error() > target:  # 2% steps: the count is good to 2%
            gg.run(int(gg.vertices * 1.02) + 1)
        lo, hi = 2, 256  # smallest grid side k reaching the target, by bisection
        while lo < hi:
            mid = (lo + hi) // 2
            if grid_mesh(z, mid * mid).rms_error() <= target:
                hi = mid
            else:
                lo = mid + 1
        k = lo
        need[str(target)] = {"greedy": gg.vertices, "grid": len(grid_mesh(z, k * k).dt.x)}
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    v = [r["vertices"] for r in rows]
    ax[0].loglog(v, [r["greedy_rms"] for r in rows], "o-", color=GLASS, label="greedy insertion")
    ax[0].loglog([r["grid_vertices"] for r in rows], [r["grid_rms"] for r in rows], "s-", color=LEAD, label="grid")
    ax[0].set_xlabel("vertices")
    ax[0].set_ylabel("RMS error (m)")
    ax[0].legend(frameon=False)
    g2 = GreedyMesh(z).run(1000)
    ax[1].imshow(z, cmap="gray", origin="upper")
    T = g2.dt.triangles
    ax[1].triplot(np.array(g2.dt.x), np.array(g2.dt.y), T, color=GOLD, lw=0.3)
    ax[1].set_xticks([])
    ax[1].set_yticks([])
    ax[1].set_title("1,000 vertices, Mount St. Helens")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "terrain.png", dpi=150)
    plt.close(fig)
    return {"metres_per_pixel": metres, "elevation": [float(z.min()), float(z.max())], "rows": rows,
            "vertices_needed": need}


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "data" / "web").mkdir(parents=True, exist_ok=True)
    m = {}
    for name, f in (("predicates", predicates_section), ("failures", failure_section),
                    ("properties", properties_section), ("scipy", scipy_section),
                    ("sampling", sampling_section), ("terrain", terrain_section)):
        t = time.perf_counter()
        m[name] = f()
        print(f"{name}: {time.perf_counter() - t:.1f} s", flush=True)
    text = json.dumps(m, indent=1, default=float)
    (ROOT / "results" / "metrics.json").write_text(text)
    web = {k: m[k] for k in ("predicates", "failures", "scipy", "terrain")}
    web["sampling"] = {k: v for k, v in m["sampling"].items()}
    (ROOT / "data" / "web" / "metrics.json").write_text(json.dumps(web, default=float))


if __name__ == "__main__":
    main()
