"""A parser for typed input: 3x^2 - 2x + 1, (x+1)(x-1), sin(x)/x, e^(2x), sqrt(x^2+1), 0.25*x.

Precedence climbing with implicit multiplication (2x, x(x+1), (a)(b), 2 sin x). ^ and ** are powers and associate
to the right; a unary minus binds looser than a power, so -x^2 is −(x²). Decimals are read exactly (0.1 is 1/10).
Names: sin, cos, tan, exp, log (also ln), atan (also arctan), sqrt, pi, e and i (the imaginary unit). Any other run
of letters is a product of one-letter variables, so xy is x·y.
"""

from __future__ import annotations

import re
from fractions import Fraction

from .expr import (HALF, I, MINUS_ONE, PI, Add, Expr, Fn, Mul, Num, Pow, Sym, canon)

FUNCS = {"sin": "sin", "cos": "cos", "tan": "tan", "exp": "exp", "log": "log", "ln": "log", "atan": "atan",
         "arctan": "atan", "sqrt": "sqrt"}
TOKEN = re.compile(r"\s*(?:(\d+\.\d*|\.\d+|\d+)|([A-Za-z]+)|(\*\*|[-+*/^(),=]))")


class ParseError(ValueError):
    pass


def tokenize(s: str):
    out, i = [], 0
    s = s.strip()
    while i < len(s):
        m = TOKEN.match(s, i)
        if not m or m.end() == i:
            raise ParseError(f"I can't read '{s[i:].strip()[:10]}' (position {i + 1})")
        num, name, op = m.groups()
        if num:
            out.append(("num", Fraction(num)))
        elif name:
            low = name
            k = 0
            while k < len(low):  # split a run like "xsin" or "xy" into names
                for f in sorted(list(FUNCS) + ["pi"], key=len, reverse=True):
                    if low.startswith(f, k):
                        out.append(("func", FUNCS[f]) if f in FUNCS else ("name", f))
                        k += len(f)
                        break
                else:
                    out.append(("name", low[k]))
                    k += 1
        else:
            out.append(("op", "^" if op == "**" else op))
        i = m.end()
    return out


class _P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else ("end", None)

    def take(self, kind=None, val=None):
        tok = self.peek()
        if (kind and tok[0] != kind) or (val and tok[1] != val):
            want = val or kind
            got = "the end" if tok[0] == "end" else f"'{tok[1]}'"
            raise ParseError(f"expected {want} but found {got}")
        self.i += 1
        return tok

    def expr(self):
        terms = [self.term()]
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.take()[1]
            t = self.term()
            terms.append(t if op == "+" else Mul(MINUS_ONE, t))
        return terms[0] if len(terms) == 1 else Add(*terms)

    def term(self):
        f = [self.unary()]
        while True:
            tok = self.peek()
            if tok in (("op", "*"), ("op", "/")):
                op = self.take()[1]
                u = self.unary()
                f.append(u if op == "*" else Pow(u, MINUS_ONE))
            elif tok[0] in ("num", "name", "func") or tok == ("op", "("):
                f.append(self.power())  # implicit multiplication
            else:
                break
        return f[0] if len(f) == 1 else Mul(*f)

    def unary(self):
        if self.peek() == ("op", "-"):
            self.take()
            return Mul(MINUS_ONE, self.unary())
        if self.peek() == ("op", "+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.peek() == ("op", "^"):
            self.take()
            ex = self.unary()  # right associative; allows x^-1
            if base == "e":
                return Fn("exp", ex)
            return Pow(_val(base), ex)
        return _val(base)

    def atom(self):
        kind, v = self.peek()
        if kind == "num":
            self.take()
            return Num(v)
        if kind == "name":
            self.take()
            if v == "e":
                return "e"
            if v == "i":
                return I
            if v == "pi":
                return PI
            return Sym(v)
        if kind == "func":
            self.take()
            if self.peek() == ("op", "("):
                self.take()
                a = self.expr()
                self.take("op", ")")
            else:
                a = self.power()  # sin x, sin 2x reads as sin(2)·x only for the first factor
            return Pow(a, HALF) if v == "sqrt" else Fn(v, a)
        if (kind, v) == ("op", "("):
            self.take()
            a = self.expr()
            self.take("op", ")")
            return a
        if kind == "end":
            raise ParseError("the input ends too early")
        raise ParseError(f"unexpected '{v}'")


def _val(b):
    return Fn("exp", Num(1)) if b == "e" else b


def parse(s: str) -> Expr:
    if not s.strip():
        raise ParseError("type an expression")
    p = _P(tokenize(s))
    e = p.expr()
    if p.peek()[0] != "end":
        raise ParseError(f"unexpected '{p.peek()[1]}'")
    return canon(_val(e))


def parse_equation(s: str):
    """'lhs = rhs' → (lhs, rhs); no '=' means rhs = 0."""
    parts = s.split("=")
    if len(parts) > 2:
        raise ParseError("use one '=' per equation")
    lhs = parse(parts[0])
    rhs = parse(parts[1]) if len(parts) == 2 else Num(0)
    return lhs, rhs


__all__ = ["parse", "parse_equation", "ParseError", "tokenize", "Sym"]
