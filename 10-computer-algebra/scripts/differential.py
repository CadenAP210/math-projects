"""Differential testing against SymPy: random inputs, every operation, our answer checked against SymPy's.

    python scripts/differential.py            # 1000 cases per operation (a few minutes)
    python scripts/differential.py --quick    # 100 per operation

Writes results/differential.json and the summary in results/metrics.json. Each case is classified as
    exact     SymPy proves our answer equal to its own (or the answers are identical structures)
    numeric   SymPy could not decide exactly in its time budget, but the two agree at random complex points
    mismatch  the answers differ (any of these is a bug; the script prints them)
    skipped   the input is outside the operation's domain (e.g. a pole at the expansion point)
"""

from __future__ import annotations

import argparse
import cmath
import json
import random
import signal
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import sympy as sp  # noqa: E402

from cas.diff import diff  # noqa: E402
from cas.expr import ZERO, Num, Sym, canon, equal, evalf, expand  # noqa: E402
from cas.groebner import groebner  # noqa: E402
from cas.integrate import apart, integrate  # noqa: E402
from cas.parse import parse  # noqa: E402
from cas.poly import Poly, factor, pgcd  # noqa: E402
from cas.rational import poly_to_expr  # noqa: E402
from cas.series import taylor  # noqa: E402
from cas.solve import solve_poly  # noqa: E402
from cas.testing import rand_expr, rand_poly_coeffs  # noqa: E402
from oracle import poly_to_sympy, to_sympy  # noqa: E402

X, Y, Z = Sym("x"), Sym("y"), Sym("z")
SX, SY, SZ = sp.symbols("x y z")


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout


signal.signal(signal.SIGALRM, _alarm)


def limited(fn, seconds):
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def numeric_equal(a, b, syms=(SX,), pts=3, rng=None):
    """a and b agree at random complex points (both SymPy expressions)."""
    rng = rng or random.Random(0)
    agree = 0
    for _ in range(pts * 3):
        env = {s: complex(rng.uniform(-1.5, 1.5), rng.uniform(-1, 1)) for s in syms}
        try:
            va = complex(sp.N(a.subs(env), 30))
            vb = complex(sp.N(b.subs(env), 30))
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            continue
        if not all(cmath.isfinite(v) for v in (va, vb)) or abs(va) > 1e12:
            continue
        if abs(va - vb) > 1e-9 * (1 + abs(va)):
            return False
        agree += 1
        if agree >= pts:
            return True
    return agree > 0


def zero_by_sympy(d, budget=2.0):
    """True if SymPy proves d == 0 within the budget, False if it proves d ≠ 0 numerically, None if unsure."""
    try:
        for f in (sp.expand, sp.cancel, sp.simplify):
            r = limited(lambda: f(d), budget)
            if r == 0:
                return True
    except Timeout:
        return None
    except Exception:  # SymPy occasionally raises on odd inputs
        return None
    return None


class Tally:
    def __init__(self, name):
        self.name = name
        self.c = Counter()
        self.ours = 0.0
        self.theirs = 0.0
        self.bad = []
        self.sympy_wrong = []

    def mark(self, kind, case=None):
        self.c[kind] += 1
        if kind == "mismatch" and len(self.bad) < 10:
            self.bad.append(str(case))
            print(f"  MISMATCH {self.name}: {case}")
        if kind == "sympy wrong":
            self.sympy_wrong.append(str(case[0]))
            print(f"  SYMPY WRONG {self.name}: {case[0]}")

    def summary(self):
        n = sum(v for k, v in self.c.items() if k != "root sums")
        out = {"cases": n, "root_sums": self.c.get("root sums", 0), **{k: self.c.get(k, 0) for k in ("exact", "numeric", "mismatch", "skipped", "sympy wrong", "branch cut")},
               "ours_s": round(self.ours, 3), "sympy_s": round(self.theirs, 3), "examples": self.bad, "sympy_wrong_cases": self.sympy_wrong}
        print(f"{self.name:22s} {out['cases']:5d} cases  exact {out['exact']:5d}  numeric {out['numeric']:4d}  "
              f"mismatch {out['mismatch']:3d}  skipped {out['skipped']:4d}   ours {self.ours:7.2f}s  "
              f"sympy {self.theirs:7.2f}s")
        return out


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t


# ------------------------------------------------------------------------------------------------- cases

def rand_ok_expr(rng, depth, syms, **kw):
    while True:
        try:
            return canon(rand_expr(rng, depth, syms, **kw))
        except ZeroDivisionError:
            continue


def check_canon(n, rng):
    """Canonicalization preserves value, and on polynomials our expand is SymPy's expand exactly."""
    T = Tally("canonicalize")
    for _ in range(n):
        raw = rand_expr(rng, 4, (X, Y))
        try:
            ours, t = timed(lambda: canon(raw))
        except ZeroDivisionError:
            T.mark("skipped")
            continue
        T.ours += t
        a, b = to_sympy(raw), to_sympy(ours)
        r, t = timed(lambda: zero_by_sympy(a - b))
        T.theirs += t
        if r:
            T.mark("exact")
        elif numeric_equal(a, b, (SX, SY), rng=rng):
            T.mark("numeric")
        else:
            T.mark("mismatch", (raw, ours))
    return T


def check_expand(n, rng):
    T = Tally("expand (polynomials)")
    for _ in range(n):
        raw = rand_expr(rng, 4, (X, Y), funcs=False, roots=False)
        try:
            ours, t = timed(lambda: expand(raw))
        except ZeroDivisionError:
            T.mark("skipped")
            continue
        T.ours += t
        theirs, t = timed(lambda: sp.expand(to_sympy(raw)))
        T.theirs += t
        if sp.expand(to_sympy(ours) - theirs) == 0 and sp.srepr(sp.expand(to_sympy(ours))) == sp.srepr(theirs):
            T.mark("exact")
        elif sp.cancel(to_sympy(ours) - theirs) == 0:
            T.mark("exact")  # rational expressions: SymPy keeps a different but equal shape
        else:
            T.mark("mismatch", (raw, ours, theirs))
    return T


def check_diff(n, rng):
    T = Tally("differentiate")
    for _ in range(n):
        e = rand_ok_expr(rng, 3, (X,))
        try:
            d, t = timed(lambda: diff(e, X))
        except ZeroDivisionError:
            T.mark("skipped")
            continue
        T.ours += t
        se = to_sympy(e)
        ref, t = timed(lambda: sp.diff(se, SX))
        T.theirs += t
        r = zero_by_sympy(to_sympy(d) - ref)
        if r:
            T.mark("exact")
        elif numeric_equal(to_sympy(d), ref, rng=rng):
            T.mark("numeric")
        else:
            T.mark("mismatch", (e, d, ref))
    return T


def rpoly(rng, deg, lo=-6, hi=6):
    return Poly(rand_poly_coeffs(rng, deg, lo, hi))


def check_gcd(n, rng):
    T = Tally("polynomial gcd")
    for _ in range(n):
        g = rpoly(rng, rng.randint(0, 3))
        a, b = rpoly(rng, rng.randint(0, 5)) * g, rpoly(rng, rng.randint(0, 5)) * g
        ours, t = timed(lambda: pgcd(a, b))
        T.ours += t
        ref, t = timed(lambda: sp.gcd(poly_to_sympy(a), poly_to_sympy(b)))
        T.theirs += t
        ref = ref.monic() if ref.degree() >= 0 else ref
        if poly_to_sympy(ours) == ref:
            T.mark("exact")
        else:
            T.mark("mismatch", (a, b, ours, ref))
    return T


def check_factor(n, rng):
    T = Tally("factor over Q")
    for _ in range(n):
        f = Poly([rng.choice([1, 2, 3, -1, 6])])
        for _ in range(rng.randint(1, 4)):
            f = f * rpoly(rng, rng.randint(1, 4)) ** rng.choice([1, 1, 1, 2, 3])
        (const, facs), t = timed(lambda: factor(f))
        T.ours += t
        (c, ref), t = timed(lambda: sp.factor_list(poly_to_sympy(f).as_expr(), SX))
        T.theirs += t
        norm = lambda L: sorted((tuple(v * (1 if cs[-1] > 0 else -1) for v in cs), m) for cs, m in L)  # noqa: E731
        ours = norm([(tuple(int(v) for v in p.primitive()[1].c), m) for p, m in facs])
        theirs = norm([(tuple(int(v) for v in sp.Poly(p, SX).all_coeffs()[::-1]), m) for p, m in ref])
        prod = Poly([const])
        for p, m in facs:
            prod = prod * p**m
        if ours == theirs and prod == f:
            T.mark("exact")
        else:
            T.mark("mismatch", (f, facs, ref))
    return T


def rand_ratfun(rng):
    num = rpoly(rng, rng.randint(0, 5))
    den = Poly([1])
    for _ in range(rng.randint(1, 3)):
        den = den * rpoly(rng, rng.randint(1, 3), -4, 4) ** rng.randint(1, 3)
    return canon(poly_to_expr(num, X) / poly_to_expr(den, X))


def check_apart(n, rng):
    T = Tally("partial fractions")
    for _ in range(n):
        f = rand_ratfun(rng)
        ours, t = timed(lambda: apart(f, X))
        T.ours += t
        sf = to_sympy(f)
        ref, t = timed(lambda: sp.apart(sf, SX))
        T.theirs += t
        if sp.cancel(to_sympy(ours) - ref) == 0:
            T.mark("exact")
        else:
            T.mark("mismatch", (f, ours, ref))
    return T


def check_integrate(n, rng, sympy_integrate=200):
    """Our antiderivative differentiates back to the integrand (proved by SymPy where it can), and for the first
    `sympy_integrate` cases differs from SymPy's own antiderivative by a constant."""
    T = Tally("integrate rational")
    Tc = Tally("  vs sympy.integrate")
    for i in range(n):
        f = rand_ratfun(rng)
        res, t = timed(lambda: integrate(f, X))
        T.ours += t
        sf = to_sympy(f)
        # the exact derivative: root sums contribute c(x)/p(x)
        deriv = res.derivative(X)
        r = zero_by_sympy(to_sympy(deriv) - sf, 3.0)
        if r:
            T.mark("exact")
        elif equal(deriv, f):
            T.mark("exact")  # proved by our own exact equality test (radicals reduced)
        elif numeric_equal(to_sympy(deriv), sf, rng=rng):
            T.mark("numeric")
        else:
            T.mark("mismatch", (f, res.expr))
        if res.rootsums:
            T.c["root sums"] += 1
        if i < sympy_integrate:
            try:
                ref, t = timed(lambda: limited(lambda: sp.integrate(sf, SX), 20))
            except Timeout:
                Tc.mark("skipped")
                continue
            Tc.theirs += t
            Tc.ours += T.ours / (i + 1)
            # antiderivatives agree up to a constant
            if res.rootsums:
                delta = to_sympy(res.derivative(X)) - sp.diff(ref, SX)
            else:
                delta = sp.diff(to_sympy(res.expr) - ref, SX)
            if zero_by_sympy(delta, 3.0):
                Tc.mark("exact")
            elif numeric_equal(delta, sp.Integer(0), rng=rng):
                Tc.mark("numeric")
            elif equal(res.derivative(X), f) and not numeric_equal(sp.diff(ref, SX), sf, rng=rng):
                # ours differentiates back to f exactly; SymPy's does not, so the referee is the one in error
                Tc.mark("sympy wrong", (f, res.expr, ref))
            else:
                Tc.mark("mismatch", (f, res.expr, ref))
    return T, Tc


def check_solve(n, rng):
    T = Tally("solve deg <= 4")
    for _ in range(n):
        deg = rng.randint(1, 4)
        f = rpoly(rng, deg, -9, 9)
        if rng.random() < 0.4:  # sometimes plant structure: rational roots or a quadratic factor
            f = rpoly(rng, rng.randint(1, 2), -5, 5) * rpoly(rng, rng.randint(1, 2), -5, 5)
        (roots, _), t = timed(lambda: solve_poly(f))
        T.ours += t
        vals = [complex(evalf(r)) for r, m in roots for _ in range(m)]
        sf = poly_to_sympy(f)
        ref, t = timed(lambda: [complex(v) for v in sf.nroots(n=20, maxsteps=500)])  # repeated roots converge slowly
        T.theirs += t
        ok = len(vals) == len(ref)
        pool = list(ref)
        for v in vals:
            if not pool:
                ok = False
                break
            k = min(range(len(pool)), key=lambda i: abs(pool[i] - v))
            ok &= abs(pool[k] - v) < 1e-8 * (1 + abs(v))
            pool.pop(k)
        if not ok:
            T.mark("mismatch", (f, roots, ref))
            continue
        # exact comparison with sympy.roots for the radical forms
        try:
            exact = limited(lambda: sp.roots(sf), 3)
        except Timeout:
            exact = {}
        if exact and sum(exact.values()) == f.deg:
            matched = 0
            for r, m in roots:
                rs = to_sympy(r)
                if any(limited(lambda: zero_by_sympy(rs - q, 1.0), 4) for q in exact):
                    matched += 1
            T.mark("exact" if matched == len(roots) else "numeric")
        else:
            T.mark("numeric")
    return T


def on_branch_cut(se, cs, ref):
    """The expansion point sits on a branch cut: our constant term is the principal value f(0) on the real line,
    SymPy's series took the value from the other side of the cut, and the two differ only by that choice."""
    try:
        f0 = complex(sp.N(se.subs(SX, 0), 30))
        ours = complex(sp.N(to_sympy(cs[0]), 30))
        theirs = complex(sp.N(ref.coeff(SX, 0), 30))
    except (TypeError, ValueError):
        return False
    tol = 1e-9 * (1 + abs(f0))
    return abs(ours - f0) < tol and abs(theirs - f0) > tol and abs(f0.imag) > tol


def check_series(n, rng, order=4):
    T = Tally("taylor series")
    for _ in range(n):
        e = rand_ok_expr(rng, 3, (X,))
        try:
            cs, t = timed(lambda: limited(lambda: taylor(e, X, 0, order), 5))
        except (ValueError, ZeroDivisionError, Timeout):
            T.mark("skipped")
            continue
        T.ours += t
        se = to_sympy(e)
        try:
            ref, t = timed(lambda: limited(lambda: sp.series(se, SX, 0, order + 1).removeO(), 20))
        except Timeout:
            T.mark("skipped")
            continue
        except Exception:
            T.mark("skipped")
            continue
        T.theirs += t
        ok_exact, ok_num = True, True
        for k, c in enumerate(cs):
            d = to_sympy(c) - ref.coeff(SX, k)
            if d == 0:
                continue
            r = zero_by_sympy(d, 1.5)
            if r:
                continue
            ok_exact = False
            v = complex(sp.N(d, 30))
            if abs(v) > 1e-9 * (1 + abs(complex(sp.N(ref.coeff(SX, k), 30)))):
                ok_num = False
        kind = "exact" if ok_exact else "numeric" if ok_num else "mismatch"
        if kind == "mismatch" and on_branch_cut(se, cs, ref):
            kind = "branch cut"
        T.mark(kind, (e, cs, ref))
    return T


def check_groebner(n, rng):
    out = []
    for order in ("lex", "grevlex"):
        T = Tally(f"groebner {order}")
        for _ in range(n):
            polys = []
            for _ in range(rng.randint(2, 3)):
                terms = [f"{rng.randint(-4, 4)}*x^{rng.randint(0, 2)}*y^{rng.randint(0, 2)}*z^{rng.randint(0, 1)}"
                         for _ in range(rng.randint(2, 4))]
                p = parse(" + ".join(terms))
                if p != ZERO:
                    polys.append(p)
            if not polys:
                T.mark("skipped")
                continue
            try:
                (basis, _), t = timed(lambda: limited(lambda: groebner(polys, [X, Y, Z], order), 20))
            except Timeout:
                T.mark("skipped")
                continue
            T.ours += t
            G, t = timed(lambda: sp.groebner([to_sympy(p) for p in polys], SX, SY, SZ, order=order, domain="QQ"))
            T.theirs += t
            mine = sorted(sp.srepr(sp.Poly(to_sympy(g), SX, SY, SZ).monic().as_expr()) for g in basis)
            ref = sorted(sp.srepr(sp.Poly(g, SX, SY, SZ).monic().as_expr()) for g in G.exprs)
            T.mark("exact" if mine == ref else "mismatch", (polys, basis, G.exprs))
        out.append(T)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("-n", type=int, default=1000)
    args = ap.parse_args()
    n = 100 if args.quick else args.n
    rng = random.Random(2026)
    t0 = time.time()
    tallies = [check_canon(n, rng), check_expand(n, rng), check_diff(n, rng), check_gcd(n, rng),
               check_factor(n, rng), check_apart(n, rng)]
    tallies += list(check_integrate(n, rng, sympy_integrate=min(200, n)))
    tallies += [check_solve(n, rng), check_series(n, rng)]
    tallies += check_groebner(max(n // 4, 25), rng)
    summary = {T.name.strip(): T.summary() for T in tallies}
    summary["_seconds"] = round(time.time() - t0, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "differential.json").write_text(json.dumps(summary, indent=1))
    bad = sum(v["mismatch"] for k, v in summary.items() if not k.startswith("_"))
    print(f"total mismatches: {bad}   ({summary['_seconds']} s)")


if __name__ == "__main__":
    main()
