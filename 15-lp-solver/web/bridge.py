"""What the page calls. Every function takes JSON-able keyword arguments and returns JSON-able data."""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from lp import geometry, ipm, simplex
from lp.certify import certify_optimal
from lp.parse import ParseError, parse
from lp.problems import klee_minty, stigler
from lp.solve import solve_lp
from lp.svm import train
from lp.transport import certify_transport, image_transport

ROOT = Path(__file__).resolve().parent.parent


def _f(v):
    return None if v is None else float(v)


def _frac(v) -> str:
    """Exact value as text: 3/4, −2, 1.5 is never produced, fractions stay fractions."""
    v = Fraction(v)
    s = str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    return s.replace("-", "−")


def _cert(cert):
    if cert is None:
        return None
    return {"kind": cert.kind, "valid": cert.valid, "exact": cert.exact, "checks": cert.checks}


def _history(hist):
    return [
        {"k": h.k, "mu": h.mu, "pres": h.primal_res, "dres": h.dual_res, "gap": h.gap, "pobj": h.pobj, "dobj": h.dobj,
         "ap": h.alpha_p, "ad": h.alpha_d, "sigma": h.sigma}
        for h in hist
    ]


def warm():
    simplex.solve(np.array([[1.0, 1.0]]), np.array([1.0]), np.array([1.0, 2.0]))
    return {"ok": True}


# ------------------------------------------------------------------------------------------------- hero


def _interior_start(std, rec, point):
    """The standard-form vector for a strictly interior point of the polytope (the analytic centre)."""
    x = np.zeros(std.A.shape[1])
    for (off, terms), v in zip(rec.var_map, point):
        if len(terms) == 1:
            k, coef = terms[0]
            x[k] = (v - float(off)) / float(coef)
        else:  # a free variable split as x⁺ − x⁻: keep both parts positive
            (kp, _), (km, _) = terms
            x[kp] = max(v, 0.0) + 1.0
            x[km] = x[kp] - v
    r = std.b - std.A @ x
    for k in range(rec.n_struct, std.A.shape[1]):
        i = int(np.flatnonzero(std.A[:, k])[0])
        x[k] = r[i] / std.A[i, k]
    return x


def specimen(key: str = "crystal", objective=None):
    sp = geometry.SPECIMENS[key]()
    c = [float(v) for v in (objective or sp.objective)]
    P = geometry.polytope(sp.G, sp.h)
    g = geometry.as_general(sp.G, sp.h, [Fraction(f"{v:.9g}") for v in c])
    std, rec = g.to_standard(exact=True)
    paths = {}
    for rule in simplex.RULES:
        r = simplex.solve(std.A, std.b, std.c, rule=rule, record_path=True)
        pts = [[float(v) for v in rec.x(p)] for p in r.path]
        steps = []
        for piv in [p for p in r.pivots if p.phase == 2]:
            # A variable entering the basis becomes positive: the path lifts off that variable's face.
            # The one leaving drops to zero: the path arrives on its face.
            off = g.face_of.get(std.names[piv.entering])
            onto = g.face_of.get(std.names[piv.leaving]) if piv.leaving < len(std.names) else None
            steps.append({"enter": std.names[piv.entering], "leave": std.names[piv.leaving] if piv.leaving < len(std.names) else "artificial",
                          "off": None if off is None else sp.labels[off], "onto": None if onto is None else sp.labels[onto]})
        paths[rule] = {"points": pts, "steps": steps, "phase1": r.phase1_pivots, "pivots": r.phase2_pivots,
                       "objective": _f(rec.objective(r.objective))}
    cp, ts = geometry.central_path(sp.G, sp.h, c, n_points=70)
    fs = std.floating()
    ri = ipm.solve(fs.A, fs.b, fs.c, record_x=True, x0=_interior_start(fs, rec, cp[0]))
    iterates = [[float(v) for v in rec.x(np.asarray(h.x))] for h in ri.history]
    # Name each face by the constraint it is.
    faces = [{"verts": f, "label": lab, "normal": list(map(float, sp.G[i]))} for i, (f, lab) in enumerate(zip(P.faces, sp.labels)) if f]
    return {
        "title": sp.title,
        "note": sp.note,
        "scale": sp.scale,
        "objective": c,
        "vertices": P.vertices.tolist(),
        "edges": P.edges,
        "faces": faces,
        "simplex": paths,
        "ipm": {"points": iterates, "iterations": ri.iterations, "objective": float(rec.objective(ri.objective))},
        "central": cp.tolist(),
    }


# ------------------------------------------------------------------------------------------------- diet


_DIET = None


def _diet():
    global _DIET
    if _DIET is None:
        _DIET = stigler()
    return _DIET


def diet(exclude=(), rule: str = "dantzig"):
    lp, d = _diet()
    keep = [j for j in range(len(lp.c)) if j not in set(exclude)]
    sub = type(lp)(
        c=[lp.c[j] for j in keep],
        A=[[row[j] for j in keep] for row in lp.A],
        senses=lp.senses,
        b=lp.b,
        names=[lp.names[j] for j in keep],
        row_names=lp.row_names,
    )
    std, rec = sub.to_standard(exact=True)
    t = time.perf_counter()
    sol = solve_lp(std.A, std.b, std.c, method="simplex", rule=rule)
    t_simplex = time.perf_counter() - t
    out = {"status": sol.status, "pivots": sol.iterations, "seconds": t_simplex, "certificate": _cert(sol.certificate)}
    fs = std.floating()
    t = time.perf_counter()
    ri = ipm.solve(fs.A, fs.b, fs.c)
    out["ipm"] = {"iterations": ri.iterations, "seconds": time.perf_counter() - t, "history": _history(ri.history),
                  "objective": ri.objective, "certificate": _cert(certify_optimal(fs.A, fs.b, fs.c, ri.x, ri.y))}
    if sol.status == "infeasible":
        y = [float(v) for v in sol.y]
        out["farkas"] = [{"nutrient": n, "weight": w} for n, w in zip(lp.row_names, y)]
        return out
    x = rec.x(sol.x)
    foods = [{"index": keep[k], "name": sub.names[k], "unit": d["foods"][keep[k]]["unit"],
              "per_day": float(v), "per_year": float(v) * 365, "exact": _frac(v)}
             for k, v in enumerate(x) if v != 0]
    foods.sort(key=lambda f: -f["per_year"])
    duals = rec.duals(sol.y)
    # How much of each nutrient the diet delivers, and its shadow price.
    nutrients = [{"name": n["name"], "min": n["min"], "got": float(sum(Fraction(str(lp.A[i][keep[k]])) * x[k] for k in range(len(x)))),
                  "price": float(duals[i]), "price_exact": _frac(duals[i])} for i, n in enumerate(d["nutrients"])]
    out.update({"cost_day": float(sol.objective), "cost_year": float(sol.objective) * 365, "cost_exact": _frac(sol.objective),
                "foods": foods, "nutrients": nutrients})
    return out


def foods():
    lp, d = _diet()
    return {"foods": [{"name": f["name"], "unit": f["unit"], "price": f["price_cents"]} for f in d["foods"]],
            "nutrients": d["nutrients"], "source": d["source"]}


# ------------------------------------------------------------------------------------------------- your own LP


def solve_text(text: str, rule: str = "bland"):
    try:
        lp, rows = parse(text)
    except ParseError as e:
        return {"error": str(e), "line": e.line_no}
    if len(lp.names) > 40 or len(lp.b) > 40:
        return {"error": "keep it to 40 variables and 40 constraints so the exact arithmetic stays quick"}
    std, rec = lp.to_standard(exact=True)
    t = time.perf_counter()
    sol = solve_lp(std.A, std.b, std.c, method="simplex", rule=rule, max_pivots=2000)
    secs = time.perf_counter() - t
    res = sol.detail
    out = {
        "status": sol.status,
        "maximize": lp.maximize,
        "pivots": sol.iterations,
        "seconds": secs,
        "certificate": _cert(sol.certificate),
        "variables": lp.names,
        "rows": rows,
        "std_names": std.names,
        "trace": [{"phase": p.phase, "enter": std.names[p.entering], "leave": std.names[p.leaving] if p.leaving < len(std.names) else "artificial",
                   "ratio": _frac(p.ratio), "objective": _frac(rec.objective(p.objective)) if p.phase == 2 else None}
                  for p in res.pivots][:200],
        "std_shape": list(std.A.shape),
    }
    const = getattr(lp, "objective_constant", 0)
    if sol.status == "optimal":
        out["x"] = [_frac(v) for v in rec.x(sol.x)]
        out["objective"] = _frac(rec.objective(sol.objective) + const)
        out["duals"] = [_frac(v) for v in rec.duals(sol.y)]
        A = [[Fraction(v) for v in r] for r in lp.A]
        x = rec.x(sol.x)
        out["slack"] = [_frac(abs(sum(a * xi for a, xi in zip(r, x)) - bi)) for r, bi in zip(A, lp.b)]
    elif sol.status == "infeasible":
        out["farkas"] = [_frac(v) for v in sol.y]
        out["farkas_rows"] = std.A.shape[0]
    elif sol.status == "unbounded":
        out["x"] = [_frac(v) for v in rec.x(sol.x)]
        ray = rec.x(res.ray) if res.ray is not None else None
        off = rec.x(np.array([Fraction(0)] * len(std.names), dtype=object))
        out["ray"] = [_frac(r - o) for r, o in zip(ray, off)] if ray is not None else None
    # The interior-point method on the same problem, for comparison.
    fs = std.floating()
    s2 = solve_lp(fs.A, fs.b, fs.c, method="ipm")
    out["ipm"] = {"status": s2.status, "iterations": s2.iterations,
                  "objective": None if s2.objective is None else float(rec.objective(s2.objective)) + float(const),
                  "history": _history(s2.detail.history) if s2.detail is not None else [],
                  "certificate": _cert(s2.certificate)}
    return out


# ------------------------------------------------------------------------------------------------- Klee–Minty


def kleeminty(n: int = 6):
    n = int(max(1, min(n, 12)))
    std, rec = klee_minty(n).to_standard(exact=n <= 8)
    out = {"n": n, "rules": {}}
    for rule in simplex.RULES:
        t = time.perf_counter()
        r = simplex.solve(std.A, std.b, std.c, rule=rule, record_path=True)
        out["rules"][rule] = {
            "pivots": r.n_pivots,
            "seconds": time.perf_counter() - t,
            "objective": [float(rec.objective(sum(ci * xi for ci, xi in zip(std.c, p)))) for p in r.path],
        }
    fs = std.floating()
    ri = ipm.solve(fs.A, fs.b, fs.c)
    out["ipm"] = {"iterations": ri.iterations, "objective": [float(-h.pobj) for h in ri.history]}
    out["optimum"] = float(5**n)
    return out


# ------------------------------------------------------------------------------------------------- transport


_DIGITS = None


def _digits():
    global _DIGITS
    if _DIGITS is None:
        _DIGITS = json.loads((ROOT / "data" / "web" / "digits.json").read_text())
    return _DIGITS


def digit(i: int):
    d = _digits()["digits"][i]
    return np.array(d["pixels"], dtype=float).reshape(28, 28) / 255.0


def transport(src: int = 0, dst: int = 1):
    a_img, b_img = digit(src), digit(dst)
    t = time.perf_counter()
    res, p, q, a, b, C = image_transport(a_img, b_img)
    secs = time.perf_counter() - t
    P = res.plan
    keep = np.argwhere(P > 1e-7)
    moves = [[float(p[i][0]), float(p[i][1]), float(q[j][0]), float(q[j][1]), float(P[i, j])] for i, j in keep]
    phi = np.full((28, 28), np.nan)
    psi = np.full((28, 28), np.nan)
    # Potentials are defined up to a constant (φ + k, ψ − k); centre them so both images are comparable.
    k = (res.phi.mean() - res.psi.mean()) / 2
    for (r, cc), v in zip(p.astype(int), res.phi - k):
        phi[r, cc] = v
    for (r, cc), v in zip(q.astype(int), res.psi + k):
        psi[r, cc] = v
    cert = certify_transport(a, b, C, P, res.phi, res.psi)
    return {
        "moves": moves,
        "cost": res.cost,
        "w2": float(np.sqrt(max(res.cost, 0))),
        "iterations": res.iterations,
        "seconds": secs,
        "sizes": [len(a), len(b), len(a) * len(b), len(a) + len(b) - 1],
        "phi": [None if np.isnan(v) else float(v) for v in phi.ravel()],
        "psi": [None if np.isnan(v) else float(v) for v in psi.ravel()],
        "certificate": cert,
        "history": _history(res.history),
        "routes": int(len(keep)),
    }


# ------------------------------------------------------------------------------------------------- SVM


def svm(points, labels, kind: str = "rbf", C: float = 1.0, gamma: float = 4.0, grid: int = 64):
    X = np.asarray(points, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(X) < 2 or len(set(y.tolist())) < 2:
        return {"error": "place points of both colours"}
    t = time.perf_counter()
    m = train(X, y, C=float(C), kind=kind, gamma=float(gamma))
    secs = time.perf_counter() - t
    g = np.linspace(0, 1, grid)
    GX, GY = np.meshgrid(g, g)
    Z = m.decision(np.column_stack([GX.ravel(), GY.ravel()])).reshape(grid, grid)
    return {
        "status": m.status,
        "iterations": m.iterations,
        "seconds": secs,
        "alpha": m.alpha.tolist(),
        "support": m.support.tolist(),
        "margin": m.on_margin.tolist(),
        "bias": m.bias,
        "objective": m.dual_objective,
        "grid": grid,
        "values": Z.ravel().round(4).tolist(),
        "train_accuracy": float((m.predict(X) == np.where(y > 0, 1, -1)).mean()),
        "history": _history(m.history),
    }


def dispatch(fn: str, args_json: str) -> str:
    args = json.loads(args_json or "{}")
    return json.dumps(globals()[fn](**args), allow_nan=False)
