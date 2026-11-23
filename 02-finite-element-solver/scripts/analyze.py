"""Every number in the README: convergence studies, adaptivity, beam theory and the bracket.

Writes results/*.png, results/metrics.json and data/results.json (the curves the web page draws without
recomputing). Takes about a minute.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fem import adaptive as A  # noqa: E402
from fem import elasticity as El  # noqa: E402
from fem import geometry as G  # noqa: E402
from fem import mesh as M  # noqa: E402
from fem import poisson as P  # noqa: E402

pi = np.pi
sine = lambda x, y: np.sin(pi * x) * np.sin(pi * y)  # noqa: E731
sine_grad = lambda x, y: (pi * np.cos(pi * x) * np.sin(pi * y), pi * np.sin(pi * x) * np.cos(pi * y))  # noqa: E731
sine_f = lambda x, y: 2 * pi**2 * sine(x, y)  # noqa: E731


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def poisson_convergence(levels=7):
    m = G.mesh_domain(G.unit_square(), 0.25)
    rows = []
    for _ in range(levels):
        t = time.perf_counter()
        s = P.solve(m, sine_f)
        sec = time.perf_counter() - t
        l2, h1 = P.errors(m, s.u, sine, sine_grad)
        rows.append({"h": m.h(), "nodes": m.n_nodes, "dofs": int(s.free.sum()), "l2": l2, "h1": h1,
                     "cg": s.iterations, "seconds": sec})
        m = M.refine_uniform(m)
    h = [r["h"] for r in rows]
    return {"rows": rows, "slope_l2": slope(h[1:], [r["l2"] for r in rows[1:]]),
            "slope_h1": slope(h[1:], [r["h1"] for r in rows[1:]]),
            "slope_cg": slope(h[1:], [r["cg"] for r in rows[1:]])}


def elasticity_convergence(levels=5):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_elasticity import MAT, manufactured

    exact, grad, body = manufactured()
    m = G.mesh_domain(G.unit_square(), 0.25)
    rows = []
    for _ in range(levels):
        K, F = El.assemble(m, MAT, body)
        s = El.solve(m, MAT, F, range(4), K=K, tol=1e-12)
        l2, h1 = El.errors(m, s.u, exact, grad)
        rows.append({"h": m.h(), "dofs": 2 * m.n_nodes, "l2": l2, "h1": h1, "cg": s.iterations})
        m = M.refine_uniform(m)
    h = [r["h"] for r in rows]
    return {"rows": rows, "slope_l2": slope(h[1:], [r["l2"] for r in rows[1:]]),
            "slope_h1": slope(h[1:], [r["h1"] for r in rows[1:]])}


def lshape(max_dofs=60000):
    ad = A.adaptive(max_dofs)
    un = A.uniform(max_dofs)
    pack = lambda st: [{"dofs": s.dofs, "h1": s.err_h1, "l2": s.err_l2, "eta": s.estimate, "elems": s.mesh.n_elems}
                       for s in st]
    return ad, un, {
        "adaptive": pack(ad), "uniform": pack(un),
        "rate_adaptive": A.rate([s.dofs for s in ad[4:]], [s.err_h1 for s in ad[4:]]),
        "rate_uniform": A.rate([s.dofs for s in un[1:]], [s.err_h1 for s in un[1:]]),
        "efficiency": [s.estimate / s.err_h1 for s in ad],
    }


def cantilever(levels=4):
    mat = El.Material(E=1000.0, nu=0.3, thickness=1.0)
    L, D, Pload = 10.0, 1.0, 1.0
    I, Gs = D**3 / 12, mat.E / (2 * (1 + mat.nu))
    eb = Pload * L**3 / (3 * mat.E * I)
    timo = eb + Pload * L / (5 / 6 * Gs * D)
    m = G.mesh_domain(G.cantilever(L, D), 0.25)
    rows = []
    for _ in range(levels):
        s = El.solve(m, mat, El.traction(m, [1], (0, -Pload / D)), [3])
        rows.append({"dofs": 2 * m.n_nodes, "tip": float(-s.u[m.nodes[:, 0] > L - 1e-9, 1].mean()), "cg": s.iterations})
        m = M.refine_uniform(m)
    t = [r["tip"] for r in rows]
    richardson = t[-1] + (t[-1] - t[-2]) ** 2 / ((t[-2] - t[-3]) - (t[-1] - t[-2]))  # Aitken
    return {"rows": rows, "euler_bernoulli": eb, "timoshenko": timo, "extrapolated": richardson}


def bracket_corner(fillet, rounds=16):
    mat = El.POLYCARBONATE
    b = G.bracket(fillet)
    m = M.label_longest_edge(G.mesh_domain(b.domain, 4.0))
    rows = []
    for k in range(rounds + 1):
        s = El.solve(m, mat, El.traction(m, b.load_tags, (0, -20 / (24 * 6)), 6), b.hole_tags)
        near = np.hypot(m.nodes[:, 0] - 24 - fillet, m.nodes[:, 1] - 96 + fillet) < fillet + 6
        peak = float(El.principal_difference(El.nodal(m, s.stress))[near].max())
        rows.append({"dofs": 2 * m.n_nodes, "peak": peak, "energy": El.strain_energy(m, mat, s.u)})
        last = (m, s)
        if k < rounds:
            m = M.bisect(m, A.dorfler(El.zz_estimate(m, s.stress), 0.3))
    return rows, last


def plot(conv, el, ad, un, lsh, cant, corners, bracket_last):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.tri import Triangulation

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    ink, red, blue = "#1d1b2e", "#c2410c", "#1d4ed8"

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    h = np.array([r["h"] for r in conv["rows"]])
    for a, key, s, name in ((ax[0], "l2", conv["slope_l2"], "L²"), (ax[1], "h1", conv["slope_h1"], "H¹ seminorm")):
        e = np.array([r[key] for r in conv["rows"]])
        a.loglog(h, e, "o-", color=ink, label=f"Poisson, slope {s:.3f}")
        e2 = np.array([r[key] for r in el["rows"]])
        h2 = np.array([r["h"] for r in el["rows"]])
        a.loglog(h2, e2 / e2[0] * e[0] * 0.5, "s--", color=blue,
                 label=f"elasticity (shifted), slope {el['slope_' + key]:.3f}")
        p = 2 if key == "l2" else 1
        a.loglog(h, e[-1] * (h / h[-1]) ** p, ":", color=red, label=f"h^{p}")
        a.set_xlabel("h (longest edge)")
        a.set_title(f"{name} error, u = sin πx sin πy")
        a.legend(frameon=False, fontsize=8)
        a.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for st, c, name, r in ((ad, red, "adaptive", lsh["rate_adaptive"]), (un, ink, "uniform", lsh["rate_uniform"])):
        ax[0].loglog([s.dofs for s in st], [s.err_h1 for s in st], "o-", color=c, ms=3, label=f"{name}, N^{r:.2f}")
    ax[0].loglog([s.dofs for s in ad], [s.estimate for s in ad], "--", color=red, alpha=0.5, label="adaptive estimate η")
    ax[0].set_xlabel("unknowns N")
    ax[0].set_title("L-shape, H¹ error of u = r^(2/3) sin(2θ/3)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(True, which="both", alpha=0.25)
    pick = next(s for s in ad if s.dofs > 2000)
    tri = Triangulation(pick.mesh.nodes[:, 0], pick.mesh.nodes[:, 1], pick.mesh.elems)
    ax[1].triplot(tri, lw=0.25, color=ink)
    ax[1].set_aspect("equal")
    ax[1].set_title(f"adaptive mesh, {pick.dofs} unknowns")
    ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(out / "lshape.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
    for (r, rows), c in zip(corners.items(), [ink, blue, red, "#7c3aed"]):
        ax[0].loglog([q["dofs"] for q in rows], [q["peak"] for q in rows], "o-", ms=3, color=c,
                     label="sharp corner" if r == 0 else f"fillet r = {r:g} mm")
    ax[0].set_xlabel("unknowns")
    ax[0].set_ylabel("peak σ₁ − σ₂ near the inner corner (MPa)")
    ax[0].set_title("20 N on the bracket tip")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(True, which="both", alpha=0.25)
    m, s = bracket_last
    scale = 5.0
    pos = m.nodes + scale * s.u
    vm = El.von_mises(s.stress)
    pc = PolyCollection(pos[m.elems], array=vm, cmap="magma", edgecolors="face", linewidths=0.2)
    ax[1].add_collection(pc)
    ax[1].autoscale()
    ax[1].set_aspect("equal")
    ax[1].axis("off")
    fig.colorbar(pc, ax=ax[1], label="von Mises stress (MPa)", shrink=0.8)
    ax[1].set_title(f"8 mm fillet, displacement ×{scale:g}")
    fig.tight_layout()
    fig.savefig(out / "bracket.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    conv = poisson_convergence()
    print(f"Poisson: L2 slope {conv['slope_l2']:.4f}, H1 slope {conv['slope_h1']:.4f}, CG iterations ~ h^{conv['slope_cg']:.2f}")
    el = elasticity_convergence()
    print(f"Elasticity: L2 slope {el['slope_l2']:.4f}, H1 slope {el['slope_h1']:.4f}")
    ad, un, lsh = lshape()
    print(f"L-shape: adaptive N^{lsh['rate_adaptive']:.3f}, uniform N^{lsh['rate_uniform']:.3f}; "
          f"efficiency {min(lsh['efficiency']):.2f}–{max(lsh['efficiency']):.2f}")
    cant = cantilever()
    print(f"Cantilever: {cant['rows'][-1]['tip']:.4f}, extrapolated {cant['extrapolated']:.4f}, "
          f"Timoshenko {cant['timoshenko']:.4f}, Euler–Bernoulli {cant['euler_bernoulli']:.4f}")
    corners = {}
    last = None
    for r in (0.0, 4.0, 8.0, 16.0):
        rows, fin = bracket_corner(r)
        corners[r] = rows
        if r == 8.0:
            last = fin
        print(f"Bracket fillet {r:g}: peaks {[round(q['peak'], 2) for q in rows[::4]]}")
    plot(conv, el, ad, un, lsh, cant, corners, last)

    tri = P.local_stiffness([[0, 0], [1, 0], [0, 1]])
    metrics = {"poisson": conv, "elasticity": el, "lshape": lsh, "cantilever": cant,
               "corners": {str(k): v for k, v in corners.items()}, "right_triangle_K": tri.tolist(),
               "seconds": time.perf_counter() - t0}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=1))
    page = {
        "poisson": [{k: r[k] for k in ("h", "dofs", "l2", "h1", "cg")} for r in conv["rows"]],
        "slopes": {"l2": conv["slope_l2"], "h1": conv["slope_h1"]},
        "lshape": {k: lsh[k] for k in ("adaptive", "uniform", "rate_adaptive", "rate_uniform")},
        "corners": {str(k): [{"dofs": q["dofs"], "peak": q["peak"]} for q in v] for k, v in corners.items()},
        "cantilever": cant,
    }
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "results.json").write_text(json.dumps(page))
    print(f"done in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
