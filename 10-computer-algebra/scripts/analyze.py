"""Benchmarks and figures for the README and the web page.

    python scripts/analyze.py          # needs results/differential.json from scripts/differential.py

Writes results/metrics.json, data/web/metrics.json and results/*.png.
"""

from __future__ import annotations

import json
import random
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sympy as sp  # noqa: E402

from cas import expr as E  # noqa: E402
from cas.expr import Sym, canon  # noqa: E402
from cas.groebner import groebner  # noqa: E402
from cas.parse import parse  # noqa: E402
from cas.poly import Poly, factor  # noqa: E402
from cas.testing import rand_expr  # noqa: E402
from oracle import poly_to_sympy, to_sympy  # noqa: E402

X = Sym("x")


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout


signal.signal(signal.SIGALRM, _alarm)


def best_of(fn, reps=3, cap=30.0):
    best = None
    for _ in range(reps):
        signal.setitimer(signal.ITIMER_REAL, cap)
        try:
            t = time.perf_counter()
            fn()
            dt = time.perf_counter() - t
        except Timeout:
            return None
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        best = dt if best is None else min(best, dt)
        if dt > 2:
            break
    return best


def irreducible(rng, d):
    while True:
        p = Poly([rng.randint(-5, 5) for _ in range(d)] + [rng.choice([1, 2, 3])])
        const, facs = factor(p)
        if len(facs) == 1 and facs[0][1] == 1 and facs[0][0].deg == d:
            return p


def factoring_benchmark():
    """Time to factor a product of two irreducible polynomials of degree d/2, by method."""
    rng = random.Random(7)
    out = []
    kron_dead = False
    for deg in (2, 4, 6, 8, 10, 12, 16, 20, 24, 32):
        a, b = irreducible(rng, deg // 2), irreducible(rng, deg - deg // 2)
        f = a * b
        z = best_of(lambda: factor(f))
        k = None if kron_dead else best_of(lambda: factor(f, method="kronecker"), reps=1, cap=60)
        if k is None:
            kron_dead = True
        s = best_of(lambda: sp.factor_list(poly_to_sympy(f).as_expr()))
        out.append({"degree": deg, "zassenhaus": z, "kronecker": k, "sympy": s})
        print(f"  degree {deg:2d}: Zassenhaus {z:.4f}s  Kronecker {k if k is None else round(k, 4)}  SymPy {s:.4f}s")
    return out


SYSTEMS = {
    "circle ∩ line": (["x^2+y^2-1", "x-y"], "x y"),
    "cyclic-3": (["x+y+z", "xy+yz+zx", "xyz-1"], "x y z"),
    "cyclic-4": (["a+b+c+d", "ab+bc+cd+da", "abc+bcd+cda+dab", "abcd-1"], "a b c d"),
    "katsura-3": (["x+2y+2z-1", "x^2+2y^2+2z^2-x", "2xy+2yz-y"], "x y z"),
    "twisted cubic": (["y-x^2", "z-x^3"], "x y z"),
}


def groebner_benchmark():
    out = []
    for name, (polys, gens) in SYSTEMS.items():
        G = [Sym(g) for g in gens.split()]
        P = [parse(p) for p in polys]
        row = {"system": name}
        for order in ("lex", "grevlex"):
            stats = {}
            t = best_of(lambda: groebner(P, G, order))
            ours, _ = groebner(P, G, order, stats)
            s = best_of(lambda: sp.groebner([to_sympy(p) for p in P], *[sp.Symbol(g.name) for g in G], order=order))
            ref = sp.groebner([to_sympy(p) for p in P], *[sp.Symbol(g.name) for g in G], order=order, domain="QQ")
            mine = sorted(sp.srepr(sp.Poly(to_sympy(g), *[sp.Symbol(v.name) for v in G]).monic().as_expr()) for g in ours)
            theirs = sorted(sp.srepr(sp.Poly(g, *[sp.Symbol(v.name) for v in G]).monic().as_expr()) for g in ref.exprs)
            row[order] = {"ours_s": t, "sympy_s": s, "size": len(ours), "same": mine == theirs, **stats}
        out.append(row)
        print(f"  {name:14s} lex {row['lex']['ours_s']:.4f}s ({row['lex']['size']} polys, same={row['lex']['same']})  "
              f"grevlex {row['grevlex']['ours_s']:.4f}s")
    return out


def termination_stats(n=3000):
    """Every rewrite over n random expressions, with the component of μ that decided the decrease."""
    rng = random.Random(11)
    names = ["W", "F", "M", "E", "N", "X"]
    by_comp = {k: 0 for k in names}
    by_rule: dict = {}
    total = 0
    for _ in range(n):
        raw = rand_expr(rng, 4, (Sym("x"), Sym("y")))
        E._Checker.log = []
        try:
            canon(raw, check_measure=True)
        except ZeroDivisionError:
            continue
        for rule, before, after in E._Checker.log:
            b = E._sorted_node(before)
            m0, m1 = E.measure(b), E.measure(after)
            k = next(i for i in range(6) if m0[i] != m1[i])
            by_comp[names[k]] += 1
            by_rule.setdefault(rule, {k2: 0 for k2 in names})[names[k]] += 1
            total += 1
    print(f"  {total} rewrites, all lowered μ; deciding component: {by_comp}")
    return {"expressions": n, "rewrites": total, "by_component": by_comp, "by_rule": by_rule}


def plots(fac, diffr):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, red, green, faint = "#1f2421", "#b8322a", "#4f7a52", "#8a938b"
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    for key, col, lab in (("zassenhaus", red, "Berlekamp–Zassenhaus (ours)"), ("kronecker", faint, "Kronecker (ours)"),
                          ("sympy", green, "SymPy factor_list")):
        pts = [(r["degree"], r[key]) for r in fac if r[key]]
        ax.plot(*zip(*pts), "o-", color=col, label=lab, lw=1.6, ms=4)
    ax.set_yscale("log")
    ax.set_xlabel("degree of f = a·b, with a and b irreducible")
    ax.set_ylabel("seconds")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "factoring.png")
    plt.close(fig)

    rows = [(k, v) for k, v in diffr.items() if not k.startswith("_") and not k.startswith("vs")]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    names = [k for k, _ in rows]
    ex = [v["exact"] for _, v in rows]
    nu = [v["numeric"] for _, v in rows]
    mm = [v["mismatch"] for _, v in rows]
    sk = [v["skipped"] + v.get("branch cut", 0) for _, v in rows]
    y = range(len(rows))
    ax.barh(y, ex, color=ink, label="proved equal")
    ax.barh(y, nu, left=ex, color=green, label="equal at random points")
    ax.barh(y, mm, left=[a + b for a, b in zip(ex, nu)], color=red, label="mismatch")
    ax.barh(y, sk, left=[a + b + c for a, b, c in zip(ex, nu, mm)], color="#d7dcd3", label="outside the domain")
    ax.set_yticks(list(y), names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("random cases")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "differential.png")
    plt.close(fig)


def main():
    diffr = json.loads((ROOT / "results" / "differential.json").read_text())
    print("Factoring")
    fac = factoring_benchmark()
    print("Gröbner bases")
    gb = groebner_benchmark()
    print("Termination")
    term = termination_stats()
    import subprocess

    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip().splitlines()[-1]
    metrics = {"differential": diffr, "factoring": fac, "groebner": gb, "termination": term, "tests": tests}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (ROOT / "data" / "web").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "web" / "metrics.json").write_text(json.dumps(metrics))
    plots(fac, diffr)
    print("tests:", tests)


if __name__ == "__main__":
    main()
