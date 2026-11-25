"""Plain-text and LaTeX printing.

Terms of a sum print in a readable order: by descending total degree in the symbols, with constants last, as in
x² + 2x + 1. The internal order of the canonical form is unaffected.
"""

from __future__ import annotations

from fractions import Fraction

from .expr import Add, Const, Fn, Mul, Num, Pow, Sym, key

PREC = {Add: 10, Mul: 20, Pow: 30}


def degree(e) -> Fraction:
    from .expr import free_symbols

    if not free_symbols(e):
        return Fraction(-1)
    if isinstance(e, Sym):
        return Fraction(1)
    if isinstance(e, Pow):
        d = degree(e.base)
        return d * e.exp.value if isinstance(e.exp, Num) else d + 1
    if isinstance(e, Mul):
        return sum((degree(a) for a in e.args if free_symbols(a)), Fraction(0))
    if isinstance(e, Add):
        return max(degree(a) for a in e.args)
    if isinstance(e, Fn):
        return Fraction(1, 2)
    if isinstance(e, Const):
        return Fraction(0) if e.name == "pi" else Fraction(-1, 2)
    return Fraction(-1)


def display_terms(e: Add):
    return sorted(e.args, key=lambda t: (-degree(t), key(_strip(t))))


def display_factors(e: Mul):
    return sorted(e.args, key=lambda f: (not isinstance(f, Num), isinstance(f, Add) or (isinstance(f, Pow) and isinstance(f.base, Add)), key(f)))


def _strip(t):
    if isinstance(t, Mul) and isinstance(t.args[0], Num):
        rest = t.args[1:]
        return rest[0] if len(rest) == 1 else Mul(*rest)
    return t


def _neg_coeff(t):
    return isinstance(t, Num) and t.value < 0 or isinstance(t, Mul) and isinstance(t.args[0], Num) and t.args[0].value < 0


def _negate(t):
    if isinstance(t, Num):
        return Num(-t.value)
    c = -t.args[0].value
    rest = t.args[1:]
    if c == 1:
        return rest[0] if len(rest) == 1 else Mul(*rest)
    return Mul(Num(c), *rest)


# ------------------------------------------------------------------------------------------------------- text

def to_str(e) -> str:
    t = type(e)
    if t is Num:
        v = e.value
        return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"
    if t is Sym or t is Const:
        return e.name
    if t is Fn:
        return f"{e.name}({to_str(e.arg)})"
    if t is Add:
        out = ""
        for i, a in enumerate(display_terms(e)):
            if i and _neg_coeff(a):
                out += " - " + _wrap(_negate(a), Add)
            elif i:
                out += " + " + _wrap(a, Add)
            else:
                out += to_str(a)
        return out
    if t is Mul:
        fs = display_factors(e)
        if isinstance(fs[0], Num) and fs[0].value < 0:
            rest = fs[1:] if fs[0].value == -1 else [Num(-fs[0].value)] + fs[1:]
            return "-" + _mul_str(rest)
        return _mul_str(fs)
    b, x = e.base, e.exp
    if isinstance(x, Num) and x.value == Fraction(1, 2):
        return f"sqrt({to_str(b)})"
    if isinstance(x, Num) and x.value < 0:
        return "1/" + (_wrap(b, Pow) if x.value == -1 else to_str(Pow(b, Num(-x.value))))
    return f"{_wrap(b, Pow)}^{_wrap(x, Pow, exp=True)}"


def _mul_str(fs):
    num = [f for f in fs if not (isinstance(f, Pow) and isinstance(f.exp, Num) and f.exp.value < 0)]
    den = [Pow(f.base, Num(-f.exp.value)) if f.exp.value != -1 else f.base for f in fs if f not in num]
    n = "*".join(_wrap(f, Mul) for f in num) if num else "1"
    if not den:
        return n
    d = "*".join(_wrap(f, Mul) for f in den)
    if len(den) == 1:
        return f"{n}/{_wrap(den[0], Mul)}" if not isinstance(den[0], Mul) else f"{n}/({d})"
    return f"{n}/({d})"


def _wrap(e, parent, exp=False) -> str:
    s = to_str(e)
    p = PREC.get(type(e), 100)
    if isinstance(e, Num) and (e.value < 0 or e.value.denominator != 1) and parent in (Mul, Pow):
        return f"({s})"
    if exp and isinstance(e, (Num, Sym)) and not (isinstance(e, Num) and (e.value < 0 or e.value.denominator != 1)):
        return s
    if p <= PREC[parent] or (exp and not isinstance(e, (Num, Sym, Const))):
        return f"({s})"
    return s


# ------------------------------------------------------------------------------------------------------ LaTeX

FN_TEX = {"sin": r"\sin", "cos": r"\cos", "tan": r"\tan", "exp": r"\exp", "log": r"\log", "atan": r"\arctan"}


def latex(e) -> str:
    t = type(e)
    if t is Num:
        v = e.value
        if v.denominator == 1:
            return str(v.numerator)
        sign = "-" if v < 0 else ""
        return rf"{sign}\frac{{{abs(v.numerator)}}}{{{v.denominator}}}"
    if t is Sym:
        return e.name if len(e.name) == 1 else rf"\mathrm{{{e.name}}}"
    if t is Const:
        return "i" if e.name == "I" else r"\pi"
    if t is Fn:
        if e.name == "exp":
            return rf"e^{{{latex(e.arg)}}}"
        return rf"{FN_TEX[e.name]}\left({latex(e.arg)}\right)"
    if t is Add:
        out = ""
        for i, a in enumerate(display_terms(e)):
            if i and _neg_coeff(a):
                out += " - " + _tex_wrap(_negate(a), Add)
            elif i:
                out += " + " + _tex_wrap(a, Add)
            else:
                out += latex(a)
        return out
    if t is Mul:
        fs = display_factors(e)
        sign = ""
        if isinstance(fs[0], Num) and fs[0].value < 0:
            sign = "-"
            fs = ([Num(-fs[0].value)] if fs[0].value != -1 else []) + fs[1:]
        num, den = [], []
        for f in fs:
            if isinstance(f, Num) and f.value.denominator != 1:
                if f.value.numerator != 1:
                    num.append(Num(f.value.numerator))
                den.append(Num(f.value.denominator))
            elif isinstance(f, Pow) and isinstance(f.exp, Num) and f.exp.value < 0:
                den.append(f.base if f.exp.value == -1 else Pow(f.base, Num(-f.exp.value)))
            else:
                num.append(f)
        if den:
            ntex = (latex(num[0]) if len(num) == 1 else _tex_product(num)) if num else "1"
            dtex = latex(den[0]) if len(den) == 1 else _tex_product(den)
            return rf"{sign}\frac{{{ntex}}}{{{dtex}}}"
        ntex = _tex_product(num) if num else "1"
        return sign + ntex
    b, x = e.base, e.exp
    if isinstance(x, Num) and x.value < 0:
        inner = b if x.value == -1 else Pow(b, Num(-x.value))
        return rf"\frac{{1}}{{{latex(inner)}}}"
    if isinstance(x, Num) and x.value == Fraction(1, 2):
        return rf"\sqrt{{{latex(b)}}}"
    if isinstance(x, Num) and x.value.numerator == 1 and x.value.denominator > 2:
        return rf"\sqrt[{x.value.denominator}]{{{latex(b)}}}"
    base = latex(b)
    if isinstance(b, (Add, Mul, Pow)) or (isinstance(b, Num) and (b.value < 0 or b.value.denominator != 1)) or isinstance(b, Fn):
        base = rf"\left({base}\right)"
    return rf"{base}^{{{latex(x)}}}"


def _tex_product(fs) -> str:
    out = []
    for i, f in enumerate(fs):
        s = latex(f)
        if isinstance(f, Add):
            s = rf"\left({s}\right)"
        if i and isinstance(f, Num):
            out.append(r"\cdot " + s)
        elif i and isinstance(fs[i - 1], Num) and isinstance(f, Num):
            out.append(r"\cdot " + s)
        else:
            out.append(s)
    return " ".join(out) if len(out) > 1 else out[0]


def _tex_wrap(e, parent) -> str:
    s = latex(e)
    if isinstance(e, Add):
        return rf"\left({s}\right)"
    return s
