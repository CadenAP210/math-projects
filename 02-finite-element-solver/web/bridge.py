"""JSON endpoints the web page calls through the shared Pyodide worker."""

from __future__ import annotations

import json
import time

import numpy as np

from fem import adaptive as A
from fem import elasticity as El
from fem import geometry as G
from fem import mesh as M
from fem import poisson as P

_cache: dict = {}
pi = np.pi


def _r(a, digits=4):
    return np.round(np.asarray(a, float), digits).tolist()


def _mesh_json(m: M.Mesh, digits=4):
    return {"nodes": _r(m.nodes, digits), "elems": m.elems.astype(int).tolist(),
            "boundary": m.bnd_edges.astype(int).tolist()}


# ---------------------------------------------------------------------------
# The bracket under polarised light.
# ---------------------------------------------------------------------------

def bracket(fillet: float, rounds: int = 9, h: float = 4.0) -> dict:
    """Mesh the bracket, grade the mesh towards high stress gradients, and solve for a 1 N load in x and in
    y. Any load is a combination of the two, so the page can move the load without solving again."""
    key = ("bracket", fillet, rounds, h)
    if key in _cache:
        return _cache[key]
    t0 = time.perf_counter()
    mat = El.POLYCARBONATE
    b = G.bracket(fillet)
    m = M.label_longest_edge(G.mesh_domain(b.domain, h))
    area = 24.0 * mat.thickness  # the loaded tip face
    its = 0
    for k in range(rounds + 1):
        K, _ = El.assemble(m, mat)
        sol = []
        for g in ((1 / area, 0.0), (0.0, 1 / area)):
            s = El.solve(m, mat, El.traction(m, b.load_tags, g, mat.thickness), b.hole_tags, K=K, tol=1e-8)
            sol.append(s)
            its += s.iterations
        if k < rounds:
            # Grade on the vertical load, the one the page starts with.
            m = M.bisect(m, A.dorfler(El.zz_estimate(m, sol[1].stress), 0.3))
    out = {
        **_mesh_json(m, 3),
        "fillet": fillet,
        "u": [_r(s.u, 7) for s in sol],
        "stress": [_r(El.nodal(m, s.stress), 6) for s in sol],
        "dofs": 2 * m.n_nodes,
        "cg": [s.iterations for s in sol],
        "cg_total": its,
        "fringe_constant": El.FRINGE_CONSTANT,
        "thickness": mat.thickness,
        "E": mat.E,
        "nu": mat.nu,
        "holes": [[12.0, 22.0, 5.0], [12.0, 70.0, 5.0]],
        "ms": (time.perf_counter() - t0) * 1000,
    }
    _cache[key] = out
    return out


# ---------------------------------------------------------------------------
# One triangle.
# ---------------------------------------------------------------------------

def triangle(pts: list[list[float]]) -> dict:
    """The local stiffness matrix of one triangle, and what you'd get by forgetting the absolute value."""
    tri = np.asarray(pts, float)
    m = M.Mesh(tri, np.array([[0, 1, 2]]), np.zeros((0, 2), int), np.zeros(0, int))
    Gr, A_ = P.gradients(m)
    signed = A_[0] * Gr[0] @ Gr[0].T
    K = abs(A_[0]) * Gr[0] @ Gr[0].T
    ang = []
    for i in range(3):
        a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
        u, v = b - a, c - a
        ang.append(float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))))
    return {"K": _r(K, 4), "signed": _r(signed, 4), "area": float(A_[0]), "grads": _r(Gr[0], 4),
            "angles": ang, "eig": _r(np.linalg.eigvalsh(K), 4)}


# ---------------------------------------------------------------------------
# A domain of your own.
# ---------------------------------------------------------------------------

def membrane(outer: list[list[float]], holes: list[list[list[float]]] | None = None, h: float = 0.08,
             refine: int = 0) -> dict:
    """−Δu = 1 with u = 0 on the boundary: a membrane under pressure, or Prandtl's stress function for a
    bar in torsion. Coordinates are in a unit-ish box."""
    t0 = time.perf_counter()
    outer = np.asarray(outer, float)
    if G.signed_area(outer) < 0:
        outer = outer[::-1]
    dom = G.Domain(outer, [np.asarray(hh, float) for hh in (holes or [])])
    try:
        m = G.mesh_domain(dom, h)
    except ValueError as e:
        return {"error": str(e)}
    t1 = time.perf_counter()
    for _ in range(refine):
        m = M.refine_uniform(m)
    s = P.solve(m, 1.0)
    t2 = time.perf_counter()
    # Prandtl's stress function is φ = 2u (∇²φ = −2), and the torsion constant is J = 2∫φ = 4∫u:
    # 0.1406 a⁴ for a square of side a.
    J = 4 * float(np.sum(P.assemble(m, 1.0)[1] * s.u))
    return {**_mesh_json(m), "u": _r(s.u, 6), "cg": s.iterations, "residuals": _r(s.residuals[::max(1, len(s.residuals) // 80)], 12),
            "mesh_ms": (t1 - t0) * 1000, "solve_ms": (t2 - t1) * 1000, "J": J, "max": float(s.u.max()),
            "quality": float(m.quality().min()), "h": m.h()}


# ---------------------------------------------------------------------------
# Convergence.
# ---------------------------------------------------------------------------

def convergence(level: int) -> dict:
    """The manufactured solution u = sin πx sin πy on the unit square after `level` uniform refinements."""
    for k in range(level + 1):  # each worker builds the levels it hasn't seen
        if ("square", k) not in _cache:
            _cache[("square", k)] = (G.mesh_domain(G.unit_square(), 0.25) if k == 0
                                     else M.refine_uniform(_cache[("square", k - 1)]))
    m = _cache[("square", level)]
    t0 = time.perf_counter()
    f = lambda x, y: 2 * pi**2 * np.sin(pi * x) * np.sin(pi * y)  # noqa: E731
    s = P.solve(m, f)
    sec = time.perf_counter() - t0
    l2, h1 = P.errors(m, s.u, lambda x, y: np.sin(pi * x) * np.sin(pi * y),
                      lambda x, y: (pi * np.cos(pi * x) * np.sin(pi * y), pi * np.sin(pi * x) * np.cos(pi * y)))
    out = {"level": level, "h": m.h(), "dofs": int(s.free.sum()), "l2": l2, "h1": h1, "cg": s.iterations, "ms": sec * 1000}
    if m.n_elems <= 1200:
        out.update(_mesh_json(m), u=_r(s.u, 5))
    return out


# ---------------------------------------------------------------------------
# Adaptive refinement on the L-shape, one step at a time.
# ---------------------------------------------------------------------------

def lshape_reset(theta: float = 0.5, h0: float = 0.25) -> dict:
    m = M.label_longest_edge(G.mesh_domain(G.l_shape(), h0))
    _cache["lshape"] = {"mesh": m, "theta": theta}
    return lshape_step(advance=False)


def lshape_step(advance: bool = True) -> dict:
    st = _cache["lshape"]
    if advance:
        st["mesh"] = M.bisect(st["mesh"], st["last"].marked)
    t0 = time.perf_counter()
    s = A.step(st["mesh"], st["theta"])
    st["last"] = s
    sec = time.perf_counter() - t0
    m = s.mesh
    send_mesh = m.n_elems <= 40000
    out = {"dofs": s.dofs, "h1": s.err_h1, "l2": s.err_l2, "eta_total": s.estimate, "marked_count": int(len(s.marked)),
           "n_elems": m.n_elems, "ms": sec * 1000}
    if send_mesh:
        mark = np.zeros(m.n_elems, bool)
        mark[s.marked] = True
        out.update(_mesh_json(m, 5), eta=_r(s.eta, 7), marked=mark.astype(int).tolist(), u=_r(s.u, 5))
    return out


def warm() -> dict:
    t0 = time.perf_counter()
    G.mesh_domain(G.unit_square(), 0.3)
    return {"ms": (time.perf_counter() - t0) * 1000}


ENDPOINTS = {"bracket": bracket, "triangle": triangle, "membrane": membrane, "convergence": convergence,
             "lshape_reset": lshape_reset, "lshape_step": lshape_step, "warm": warm}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
