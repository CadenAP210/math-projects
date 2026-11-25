"""Each operation with its steps, as LaTeX. This is what the web page shows.

Every function returns {"input": tex, "result": tex, "steps": [{"text": …, "tex": …}], …}.
"""

from __future__ import annotations

from fractions import Fraction

from . import expr as E
from .diff import Steps, diff
from .expr import Add, Mul, Num, Pow, Sym, canon, expand, free_symbols, measure
from .groebner import groebner as _groebner
from .groebner import solve_system
from .integrate import apart, apart_terms, integrate
from .parse import parse, parse_equation
from .poly import Poly, factor, pgcd, rational_roots, squarefree
from .printing import latex
from .rational import poly_to_expr, ratfun_to_expr, to_poly, to_ratfun
from .series import taylor
from .solve import solve_poly

Q = Fraction


def _step(text, e=None, tex=None):
    return {"text": text, "tex": tex if tex is not None else (latex(e) if e is not None else "")}


def _var(s: str, e) -> Sym:
    if s and s.strip():
        return Sym(s.strip())
    fs = sorted(free_symbols(e), key=lambda v: v.name)
    return fs[0] if fs else Sym("x")


def _poly_tex(p: Poly, x: Sym) -> str:
    return latex(poly_to_expr(p, x))


# ------------------------------------------------------------------------------------------------ simplify

def simplify(s: str):
    raw = parse_raw(s)
    E._Checker.log = []
    out = canon(raw, check_measure=True)
    log = E._Checker.log
    steps = []
    names = {"add": "Combine like terms and sort the sum", "mul": "Combine powers of equal bases and fold numbers",
             "mul-zero": "A factor is zero", "pow": "Power rules", "fn": "Known function values"}
    seen = 0
    for rule, before, after in log:
        if seen >= 12:
            break
        if before == after or latex(before) == latex(after):
            continue
        steps.append({"text": names.get(rule, rule), "tex": latex(before) + r" \;\to\; " + latex(after),
                      "measure": [list(measure(E._sorted_node(before))), list(measure(after))]})
        seen += 1
    extra = {}
    ex = expand(out)
    if ex != out:
        extra["expanded"] = latex(ex)
    x = _var("", out)
    r = to_ratfun(out, x) if len(free_symbols(out)) <= 1 else None
    if r is not None and r[1].deg > 0:
        extra["cancelled"] = latex(ratfun_to_expr(r[0], r[1], x))
    return {"input": latex(raw), "result": latex(out), "steps": steps, "rewrites": len(log),
            "measure_in": list(measure(raw)), "measure_out": list(measure(out)), **extra}


def parse_raw(s):
    """Parse without canonicalizing, to show the canonicalizer's work."""
    from .parse import _P, _val, tokenize

    p = _P(tokenize(s))
    e = p.expr()
    if p.peek()[0] != "end":
        from .parse import ParseError

        raise ParseError(f"unexpected '{p.peek()[1]}'")
    return _val(e)


# ------------------------------------------------------------------------------------------------ derivative

RULE_TEXT = {
    "sum": "Sum rule", "product": "Product rule", "quotient": "Quotient rule (product rule with a power −1)",
    "power": "Power rule", "power and chain": "Power rule with the chain rule",
    "exponential (f^g = exp(g log f))": "Variable exponent: f^g = e^{g log f}",
}


def derivative(s: str, var: str = ""):
    e = parse(s)
    x = _var(var, e)
    st = Steps()
    d = diff(e, x, st)
    steps = []
    for rule, sub, dsub in st.items:
        if isinstance(sub, Sym):
            continue
        text = RULE_TEXT.get(rule, (rule.replace(" and chain", "") + " rule, with the chain rule") if "chain" in rule
                             else rule + " rule")
        steps.append(_step(text, tex=rf"\frac{{d}}{{d{x.name}}}\left[{latex(sub)}\right] = {latex(dsub)}"))
    out = {"input": rf"\frac{{d}}{{d{x.name}}}\left[{latex(e)}\right]", "result": latex(d), "steps": steps,
           "plain": str(d)}
    r = to_ratfun(d, x) if len(free_symbols(d)) <= 1 else None
    if r is not None and r[1].deg > 0:
        one = ratfun_to_expr(r[0], r[1], x)
        if latex(one) != out["result"]:
            out["cancelled"] = latex(one)
    return out


# ------------------------------------------------------------------------------------------------ factor

def factorize(s: str, var: str = ""):
    e = parse(s)
    x = _var(var, e)
    f = to_poly(e, x)
    if f is None:
        raise ValueError(f"factoring needs a polynomial in {x.name} with rational coefficients")
    steps = []
    content, prim = f.primitive()
    if content != 1:
        steps.append(_step(f"Take out the content {content}", tex=rf"{latex(Num(content))}\left({_poly_tex(prim, x)}\right)"))
    lc, sq = squarefree(prim)
    if any(a.deg > 0 for a in sq[1:]):
        steps.append(_step("Square-free factorization (Yun): split off repeated factors with gcd(f, f′)",
                           canon(Mul(*[Pow(poly_to_expr(a, x), Num(i + 1)) for i, a in enumerate(sq) if a.deg > 0]))))
    rr = rational_roots(prim)
    if rr:
        steps.append(_step("Rational roots p/q, with p dividing the constant term and q the leading coefficient",
                           tex=", ".join(latex(Num(r)) for r in rr)))
    info = []
    const, facs = factor(f, info=info)
    for d in info:
        if d.get("modular", 1) > 1 or d.get("p"):
            steps.append(_step(
                f"Berlekamp–Zassenhaus on the degree-{d['degree']} square-free part: it splits into {d['modular']} "
                f"factor{'s' if d['modular'] != 1 else ''} modulo p = {d['p']}"
                + (f"; Hensel-lift to modulus {d['p']}^{2 ** (d['k'] - 1).bit_length() if d['k'] else 1}, then try "
                   f"{d['subsets']} products of lifted factors" if d["modular"] > 1 else ", so it is irreducible")))
    result = canon(Mul(Num(const), *[Pow(poly_to_expr(p, x), Num(m)) for p, m in facs]))
    return {"input": latex(e), "result": latex(result), "steps": steps,
            "factors": [[_poly_tex(p, x), m] for p, m in facs]}


def gcd(s1: str, s2: str, var: str = ""):
    a_e, b_e = parse(s1), parse(s2)
    x = _var(var, Add(a_e, b_e))
    a, b = to_poly(a_e, x), to_poly(b_e, x)
    if a is None or b is None:
        raise ValueError("gcd needs two polynomials")
    steps = []
    r0, r1 = a, b
    while r1:
        q, r = r0.divmod(r1)
        steps.append(_step("Divide", tex=rf"{_poly_tex(r0, x)} = \left({_poly_tex(q, x)}\right)\left({_poly_tex(r1, x)}\right)"
                                         + (rf" + \left({_poly_tex(r, x)}\right)" if r else "")))
        r0, r1 = r1, r
    g = r0.monic()
    steps.append(_step("The last nonzero remainder, made monic, is the gcd", tex=_poly_tex(g, x)))
    return {"input": rf"\gcd\left({latex(a_e)},\; {latex(b_e)}\right)", "result": _poly_tex(g, x), "steps": steps}


# ------------------------------------------------------------------------------------------- partial fractions

def partial_fractions(s: str, var: str = ""):
    e = parse(s)
    x = _var(var, e)
    r = to_ratfun(e, x)
    if r is None:
        raise ValueError("partial fractions need a rational function")
    n, d = r
    steps = [_step("As one fraction in lowest terms", ratfun_to_expr(n, d, x))]
    const, facs = factor(d)
    steps.append(_step("Factor the denominator over ℚ",
                       canon(Mul(Num(const), *[Pow(poly_to_expr(p, x), Num(m)) for p, m in facs]))))
    S, terms = apart_terms(n, d)
    if S:
        steps.append(_step("Polynomial part from division", poly_to_expr(S, x)))
    steps.append(_step("Split the numerator between the factors with the extended Euclidean algorithm, then expand "
                       "each piece in powers of its factor"))
    parts = [latex(poly_to_expr(S, x))] if S else []
    for c, p, k in terms:
        parts.append(latex(canon(Mul(poly_to_expr(c, x), Pow(poly_to_expr(p, x), Num(-k))))))
    tex = " + ".join(parts).replace("+ -", "- ")
    return {"input": latex(e), "result": tex, "steps": steps}


# --------------------------------------------------------------------------------------------- integrate

def antiderivative(s: str, var: str = ""):
    e = parse(s)
    x = _var(var, e)
    res = integrate(e, x)
    steps = [_step(t, v) for t, v in res.steps]
    parts = [latex(res.expr)] if res.expr != E.ZERO or not res.rootsums else []
    for rs in res.rootsums:
        a = Sym("α")
        dp = rs.p.diff()
        coeff = canon(Mul(poly_to_expr(rs.c, a), Pow(poly_to_expr(dp, a), Num(-1))))
        term = (rf"\sum_{{{_poly_tex(rs.p, a)} = 0}} {latex(coeff)}\,\log\left({x.name} - α\right)")
        parts.append(term)
        steps.append(_step("A factor of degree ≥ 3 with irrational residues: a sum over its roots α", tex=term))
    tex = (" + ".join(parts).replace("+ -", "- ") + " + C").replace("α", r"\alpha ")
    for st in steps:
        st["tex"] = st["tex"].replace("α", r"\alpha ")
    return {"input": rf"\int {latex(e)}\, d{x.name}", "result": tex, "steps": steps}


# ------------------------------------------------------------------------------------------------- solve

def solve(s: str, var: str = ""):
    lhs, rhs = parse_equation(s)
    x = _var(var, Add(lhs, rhs))
    r = to_ratfun(canon(Add(lhs, Mul(E.MINUS_ONE, rhs))), x)
    if r is None:
        raise ValueError(f"the solver handles polynomial (and rational) equations in {x.name}")
    num, den = r
    steps = [_step("Move everything to one side and clear denominators", tex=_poly_tex(num, x) + " = 0")]
    roots, info = solve_poly(num)
    const, facs = factor(num)
    if len(facs) > 1 or (facs and facs[0][1] > 1):
        steps.append(_step("Factor over ℚ", canon(Mul(Num(const), *[Pow(poly_to_expr(p, x), Num(m)) for p, m in facs]))))
    sols = []
    for item in info:
        steps.append(_step(f"{_ord(item['factor'].deg)} factor: {item['method']}",
                           tex=_poly_tex(item["factor"], x) + " = 0"))
        for n in item["notes"]:
            steps.append(_step(n))
        for root in item["roots"]:
            z = E.evalf(root)
            sols.append({"tex": f"{x.name} = {latex(root)}", "mult": item["mult"],
                         "approx": _fmt_complex(z), "residual": abs(complex(num(z)))})
    # roots of the denominator are not solutions
    return {"input": latex(lhs) + " = " + latex(rhs), "result": ",\\quad ".join(s["tex"] for s in sols),
            "solutions": sols, "steps": steps}


def _ord(n):
    return {1: "Linear", 2: "Quadratic", 3: "Cubic", 4: "Quartic"}.get(n, f"Degree-{n}")


def _fmt_complex(z: complex) -> str:
    re, im = z.real, z.imag
    if abs(im) < 1e-12:
        return f"{re:.10g}"
    if abs(re) < 1e-12:
        return f"{im:.10g}i"
    return f"{re:.10g} {'+' if im >= 0 else '−'} {abs(im):.10g}i"


# ------------------------------------------------------------------------------------------------- series

def series(s: str, var: str = "", point: str = "0", order: int = 6):
    e = parse(s)
    x = _var(var, e)
    a = parse(point or "0")
    cs = taylor(e, x, a, order)
    h = x.name if a == E.ZERO else rf"\left({x.name} - {latex(a)}\right)" if not (
        isinstance(a, Num) and a.value < 0) else rf"\left({x.name} + {latex(Num(-a.value))}\right)"
    terms = []
    for k, c in enumerate(cs):
        if c == E.ZERO:
            continue
        mono = "" if k == 0 else (h if k == 1 else f"{h}^{{{k}}}")
        ct = latex(c)
        if isinstance(c, Add) and k:
            ct = rf"\left({ct}\right)"
        if k and c == E.ONE:
            ct = ""
        elif k and c == E.MINUS_ONE:
            ct = "-"
        terms.append(ct + ("\\," if ct not in ("", "-") and k else "") + mono if k else ct)
    tex = " + ".join(terms).replace("+ -", "- ") if terms else "0"
    tex += rf" + O\left({h if True else ''}^{{{order + 1}}}\right)"
    steps = [_step("Expand with truncated power-series arithmetic: products are convolutions, and each function "
                   "is composed through its differential equation")]
    for k, c in enumerate(cs[:4]):
        steps.append(_step(f"Coefficient of {x.name if a == E.ZERO else '(' + x.name + ' − ' + str(a) + ')'}^{k}", c))
    return {"input": latex(e), "result": tex, "steps": steps, "coefficients": [latex(c) for c in cs]}


# ------------------------------------------------------------------------------------------------ systems

def system(lines: str, vars_: str = "", order: str = "lex"):
    eqs = [ln for ln in lines.replace(";", "\n").split("\n") if ln.strip()]
    polys = []
    for ln in eqs:
        l, r = parse_equation(ln)
        polys.append(canon(Add(l, Mul(E.MINUS_ONE, r))))
    if vars_.strip():
        gens = [Sym(v) for v in vars_.replace(",", " ").split()]
    else:
        gens = sorted(set().union(*[free_symbols(p) for p in polys]), key=lambda v: v.name)
    stats = {}
    if order == "lex":
        basis, sols, exact, notes = solve_system(polys, gens, stats)
    else:
        basis, _ = _groebner(polys, gens, order, stats)
        sols, exact, notes = None, True, []
    steps = [_step(f"Buchberger's algorithm ({order} order, {' > '.join(g.name for g in gens)}): "
                   f"{stats['pairs']} S-polynomials reduced, {stats['zero']} of them to zero; "
                   f"{stats['skipped_coprime']} pairs skipped by the product criterion and "
                   f"{stats['skipped_chain']} by the chain criterion")]
    for n in notes:
        steps.append(_step(n))
    out_sols = []
    if sols:
        steps.append(_step("The lex basis is triangular: solve the last polynomial, then substitute upward"))
        for sl in sols:
            out_sols.append({"tex": r",\; ".join(f"{g.name} = {latex(sl[g])}" for g in gens),
                             "approx": ", ".join(f"{g.name} ≈ {_fmt_complex(E.evalf(sl[g]))}" for g in gens)})
    return {"input": r"\begin{cases}" + r"\\ ".join(latex(p) + " = 0" for p in polys) + r"\end{cases}",
            "result": r"\left\{" + r",\; ".join(latex(b) for b in basis) + r"\right\}", "basis": [latex(b) for b in basis],
            "solutions": out_sols, "exact": exact, "steps": steps}


__all__ = ["simplify", "derivative", "factorize", "gcd", "partial_fractions", "antiderivative", "solve", "series",
           "system", "apart", "pgcd", "Q"]
