"""Immutable expression trees and the canonicalizer.

Nodes: Num (an exact Fraction), Sym (a variable), Const (I, pi), Add, Mul, Pow and Fn (a named function of one
argument). Subtraction is a + (−1)·b and division is a·b^(−1), so there are no Sub or Div nodes.

The canonicalizer rewrites innermost first: it canonicalizes the children, then applies the rules below at the node
until none applies. Arguments of Add and Mul are kept sorted, which makes them multisets (rewriting modulo
associativity and commutativity).

    flatten     Add(…, Add(a, b), …) → Add(…, a, b, …), and the same for Mul
    fold        numbers in an Add or a Mul combine into one; Pow(number, number) folds when the result is rational
    identity    x + 0 → x, x·1 → x, x·0 → 0, x⁰ → 1, x¹ → x, 1ˣ → 1, a one-argument Add or Mul → its argument
    like terms  c₁·t + c₂·t → (c₁ + c₂)·t
    like bases  t^a · t^b → t^(a+b), with a bare t read as t¹
    distribute  (f₁·f₂·…)ⁿ → f₁ⁿ·f₂ⁿ·… for integer n
    power       (x^k)ⁿ → x^(k·n) for rational k and integer n
    unit        I² → −1, I⁴ → 1, I⁵ → I and so on; inside a product I³ and I⁻¹ become −I
    exp         exp(a)·exp(b) → exp(a + b) for distinct a, b (exp(a)·exp(a) is exp(a)²), exp(0) → 1, exp(log x) → x
    values      sin 0 → 0, cos 0 → 1, log 1 → 0, sin π → 0, cos π → −1, tan 0 → 0, atan 0 → 0

Termination. The measure is the tuple μ = (W, F, M, E, N, X), compared lexicographically:

    W  2 for every symbol, constant and function node (numbers weigh nothing)
    F  the number of Pow nodes whose exponent is not an integer
    M  the number of Mul nodes
    E  the sum, over Pow nodes with an integer exponent, of the number of Mul nodes inside the base
    N  the number of nodes
    X  the sum of |p| + q over the numbers p/q

W, F, M, N and X are sums over nodes, so they behave the same inside any context. E is not quite: a Pow above the
rewritten subterm counts its Mul nodes. But E is only consulted when W, F and M are tied, and then the subterm's Mul
count is unchanged, so the ancestors' share of E is unchanged too. So a rewrite that lowers μ at a subterm lowers μ
for the whole term. Each rule lowers μ:

    flatten       M − 1 (products) or N − 1 (sums), W and F unchanged
    fold          N falls; for a fractional power of a number F falls first; Mul(2, 3) → 6 lowers M
    identity      x·0, x⁰ and 1ˣ delete a weighted subterm (W); the others delete a node (M or N)
    like terms    the repeated term weighs at least 2, and one copy of it disappears (W)
    like bases    one copy of the base disappears (W)
    distribute    W, F and M are unchanged and E falls by one: the Mul that was inside an integer power is now above it
    power         a fractional k makes F fall when k·n is an integer; otherwise E or N falls
    unit          N falls (I⁵ → I), or W falls when two factors of I meet; I⁷ → I³ lowers X
    exp           exp(a)·exp(b) loses a function node (W); the values lose one too

Two rules a reader might expect are left out because they raise μ: exp(a)ⁿ → exp(n·a) adds a Mul, and
(x^y)ⁿ → x^(n·y) adds a Mul in the exponent. A lone I³ or I⁻¹ is also left alone (it is −I only inside a product).

μ takes values in ℕ⁶, where the lexicographic order is well founded, so canonicalization always terminates.
Multiplying out products of sums raises μ and is not part of the canonical form; `expand` does it, and terminates
because it is defined by recursion on the term and never re-expands its own output.

`check_measure=True` (used by the tests) asserts the decrease at every rule application.
"""

from __future__ import annotations

import cmath
import math
from fractions import Fraction
from functools import total_ordering

FUNCTIONS = ("sin", "cos", "tan", "exp", "log", "atan")


class Expr:
    __slots__ = ("_hash",)

    # ------------------------------------------------------------------ arithmetic builds canonical results
    def __add__(self, o):
        return canon(Add(self, wrap(o)))

    def __radd__(self, o):
        return canon(Add(wrap(o), self))

    def __sub__(self, o):
        return canon(Add(self, Mul(Num(-1), wrap(o))))

    def __rsub__(self, o):
        return canon(Add(wrap(o), Mul(Num(-1), self)))

    def __mul__(self, o):
        return canon(Mul(self, wrap(o)))

    def __rmul__(self, o):
        return canon(Mul(wrap(o), self))

    def __truediv__(self, o):
        return canon(Mul(self, Pow(wrap(o), Num(-1))))

    def __rtruediv__(self, o):
        return canon(Mul(wrap(o), Pow(self, Num(-1))))

    def __pow__(self, o):
        return canon(Pow(self, wrap(o)))

    def __rpow__(self, o):
        return canon(Pow(wrap(o), self))

    def __neg__(self):
        return canon(Mul(Num(-1), self))

    def __lt__(self, o):
        return key(self) < key(o)

    def __repr__(self):
        from .printing import to_str

        return to_str(self)

    @property
    def args(self) -> tuple:
        return ()


class Num(Expr):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = Fraction(value)
        self._hash = hash(self.value)  # equal to the hash of the plain number, since Num(5) == 5

    def __eq__(self, o):
        if isinstance(o, (int, Fraction)):
            return self.value == o
        return isinstance(o, Num) and o.value == self.value

    def __hash__(self):
        return self._hash


class Sym(Expr):
    __slots__ = ("name",)

    def __init__(self, name: str):
        self.name = name
        self._hash = hash(("Sym", name))

    def __eq__(self, o):
        return isinstance(o, Sym) and o.name == self.name

    def __hash__(self):
        return self._hash


class Const(Expr):
    """I (the imaginary unit) and pi."""

    __slots__ = ("name",)

    def __init__(self, name: str):
        assert name in ("I", "pi")
        self.name = name
        self._hash = hash(("Const", name))

    def __eq__(self, o):
        return isinstance(o, Const) and o.name == self.name

    def __hash__(self):
        return self._hash


class _Nary(Expr):
    __slots__ = ("_args",)

    def __init__(self, *args):
        self._args = tuple(args)
        self._hash = hash((type(self).__name__, self._args))

    @property
    def args(self):
        return self._args

    def __eq__(self, o):
        return type(o) is type(self) and o._hash == self._hash and o._args == self._args

    def __hash__(self):
        return self._hash


class Add(_Nary):
    __slots__ = ()


class Mul(_Nary):
    __slots__ = ()


class Pow(_Nary):
    __slots__ = ()

    def __init__(self, base, exp):
        super().__init__(base, exp)

    @property
    def base(self):
        return self._args[0]

    @property
    def exp(self):
        return self._args[1]


class Fn(Expr):
    __slots__ = ("name", "arg")

    def __init__(self, name: str, arg: Expr):
        assert name in FUNCTIONS, name
        self.name = name
        self.arg = arg
        self._hash = hash(("Fn", name, arg))

    @property
    def args(self):
        return (self.arg,)

    def __eq__(self, o):
        return isinstance(o, Fn) and o.name == self.name and o.arg == self.arg

    def __hash__(self):
        return self._hash


I = Const("I")
PI = Const("pi")
ZERO, ONE, MINUS_ONE, HALF = Num(0), Num(1), Num(-1), Num(Fraction(1, 2))


def wrap(x) -> Expr:
    if isinstance(x, Expr):
        return x
    if isinstance(x, (int, Fraction)):
        return Num(x)
    if isinstance(x, str):
        return Sym(x)
    raise TypeError(f"can't make an expression from {x!r}")


def symbols(names: str):
    out = tuple(Sym(n) for n in names.replace(",", " ").split())
    return out[0] if len(out) == 1 else out


def rebuild(e: Expr, args) -> Expr:
    """The same kind of node with new arguments (not canonicalized)."""
    if isinstance(e, Add):
        return Add(*args)
    if isinstance(e, Mul):
        return Mul(*args)
    if isinstance(e, Pow):
        return Pow(*args)
    if isinstance(e, Fn):
        return Fn(e.name, args[0])
    return e


# --------------------------------------------------------------------------------------------- order and measure

_RANK = {Num: 0, Const: 1, Sym: 2, Fn: 3, Pow: 4, Mul: 5, Add: 6}


def key(e: Expr):
    """A total order on expressions. Arguments of Add and Mul are sorted by it."""
    t = type(e)
    if t is Num:
        return (0, e.value)
    if t is Const or t is Sym:
        return (_RANK[t], e.name)
    if t is Fn:
        return (3, e.name, key(e.arg))
    return (_RANK[t], len(e.args), tuple(key(a) for a in e.args))


def _is_int(e: Expr) -> bool:
    return isinstance(e, Num) and e.value.denominator == 1


def _muls(e: Expr) -> int:
    return (type(e) is Mul) + sum(_muls(a) for a in e.args)


def measure(e: Expr) -> tuple:
    """μ = (W, F, M, E, N, X). Every canonicalizing rewrite lowers it."""
    t = type(e)
    if t is Num:
        return (0, 0, 0, 0, 1, abs(e.value.numerator) + e.value.denominator)
    if t is Sym or t is Const:
        return (2, 0, 0, 0, 1, 0)
    out = [2 if t is Fn else 0, 0, int(t is Mul), 0, 1, 0]
    if t is Pow:
        if _is_int(e.exp):
            out[3] += _muls(e.base)
        else:
            out[1] += 1
    for a in e.args:
        for i, v in enumerate(measure(a)):
            out[i] += v
    return tuple(out)


# ------------------------------------------------------------------------------------------------ canonicalizer

class _Checker:
    on = False
    log: list = []


def _record(before: Expr, after: Expr, rule: str):
    if _Checker.on:
        b = _sorted_node(before)
        if b != after:
            _Checker.log.append((rule, before, after))
            mb, ma = measure(b), measure(after)
            if not ma < mb:
                raise AssertionError(f"rule {rule} did not lower the measure: {before} → {after}: {mb} → {ma}")
    return after


def _sorted_node(e: Expr) -> Expr:
    if isinstance(e, (Add, Mul)):
        return type(e)(*sorted(e.args, key=key))
    return e


def canon(e: Expr, check_measure: bool = False) -> Expr:
    if check_measure:
        prev = _Checker.on
        _Checker.on = True
        try:
            return canon(e)
        finally:
            _Checker.on = prev
    t = type(e)
    if t is Num or t is Sym or t is Const:
        return e
    if t is Fn:
        return _fn(Fn(e.name, canon(e.arg)))
    args = [canon(a) for a in e.args]
    if t is Add:
        return _add(Add(*args))
    if t is Mul:
        return _mul(Mul(*args))
    return _pow(args[0], args[1])


def _split_coeff(term: Expr):
    """term = c · rest, with c rational and rest None for a number."""
    if isinstance(term, Num):
        return term.value, None
    if isinstance(term, Mul) and isinstance(term.args[0], Num):
        rest = term.args[1:]
        return term.args[0].value, rest[0] if len(rest) == 1 else Mul(*rest)
    return Fraction(1), term


def _add(node: Add) -> Expr:
    flat = []
    for a in node.args:
        flat.extend(a.args if isinstance(a, Add) else (a,))
    const = Fraction(0)
    coeffs: dict = {}
    order = []
    for a in flat:
        c, rest = _split_coeff(a)
        if rest is None:
            const += c
        else:
            if rest not in coeffs:
                coeffs[rest] = Fraction(0)
                order.append(rest)
            coeffs[rest] += c
    terms = []
    for rest in order:
        c = coeffs[rest]
        if c == 0:
            continue
        if c == 1:
            terms.append(rest)
        else:
            parts = rest.args if isinstance(rest, Mul) else (rest,)
            terms.append(Mul(Num(c), *parts))
    terms.sort(key=key)
    if const != 0:
        terms.insert(0, Num(const))
    if not terms:
        out = ZERO
    elif len(terms) == 1:
        out = terms[0]
    else:
        out = Add(*terms)
    return _record(node, out, "add")


def _base_exp(f: Expr):
    if isinstance(f, Pow):
        return f.base, f.exp
    return f, ONE


def _mul(node: Mul) -> Expr:
    flat = []
    for a in node.args:
        flat.extend(a.args if isinstance(a, Mul) else (a,))
    coeff = Fraction(1)
    exps: dict = {}
    order = []
    exp_args = []
    for a in flat:
        if isinstance(a, Num):
            coeff *= a.value
            continue
        b, e = _base_exp(a)
        if b not in exps:
            exps[b] = []
            order.append(b)
        exps[b].append(e)
    if coeff == 0:
        return _record(node, ZERO, "mul-zero")
    factors = []
    for b in order:
        es = exps[b]
        e = es[0] if len(es) == 1 else canon(Add(*es))
        p = b if e == ONE else _pow(b, e)
        if p == Pow(I, Num(3)) or p == Pow(I, MINUS_ONE):
            coeff, p = -coeff, I
        if isinstance(p, Fn) and p.name == "exp":
            exp_args.append(p.arg)  # exp(a)·exp(b) = exp(a + b), for factors that are plain exponentials
            continue
        c, rest = _split_coeff(p)
        coeff *= c
        if rest is not None:
            factors.extend(rest.args if isinstance(rest, Mul) else (rest,))
    if exp_args:
        a = exp_args[0] if len(exp_args) == 1 else canon(Add(*exp_args))
        p = _fn(Fn("exp", a))
        c, rest = _split_coeff(p)
        coeff *= c
        if rest is not None:
            factors.extend(rest.args if isinstance(rest, Mul) else (rest,))
    if coeff == 0:
        return _record(node, ZERO, "mul-zero")
    bases = [_base_exp(f)[0] for f in factors]
    if len(set(bases)) < len(bases) or sum(isinstance(f, Fn) and f.name == "exp" for f in factors) > 1:
        # combining can expose a base that is already present, e.g. (x·y)^½·(x·y)^½·x = x·y·x, or
        # exp(a)·exp(b)·exp(a + b) = exp(a + b)·exp(a + b); a second pass merges them, lowering W, so it terminates
        return _record(node, _mul(Mul(Num(coeff), *factors)), "mul")
    factors.sort(key=key)
    if coeff != 1:
        factors.insert(0, Num(coeff))
    if not factors:
        out = Num(coeff)
    elif len(factors) == 1:
        out = factors[0]
    else:
        out = Mul(*factors)
    return _record(node, out, "mul")


def _int_root(n: int, q: int):
    """The integer r ≥ 0 with r^q = n, or None."""
    if n < 0:
        return None
    r = round(n ** (1.0 / q)) if n < 2**1000 else int(math.isqrt(n)) if q == 2 else None
    if r is None:
        return None
    for c in (r - 1, r, r + 1):
        if c >= 0 and c**q == n:
            return c
    return None


def _pow(b: Expr, e: Expr) -> Expr:
    node = Pow(b, e)
    out = _pow_rules(b, e)
    return _record(node, out, "pow") if out is not None else node


def _pow_rules(b: Expr, e: Expr):
    if e == ZERO:
        if b == ZERO:
            raise ZeroDivisionError("0^0 is undefined")
        return ONE
    if e == ONE:
        return b
    if b == ONE:
        return ONE
    if b == ZERO:
        if isinstance(e, Num) and e.value > 0:
            return ZERO
        if isinstance(e, Num):
            raise ZeroDivisionError("division by zero")
        return None
    if isinstance(b, Num) and isinstance(e, Num):
        bv, ev = b.value, e.value
        if ev.denominator == 1:
            return Num(bv ** int(ev))
        if bv > 0:
            q = ev.denominator
            rn, rd = _int_root(bv.numerator, q), _int_root(bv.denominator, q)
            if rn is not None and rd is not None:
                return Num(Fraction(rn, rd) ** ev.numerator)
        return None
    if b == I and _is_int(e):
        n = int(e.value)
        r = n % 4
        if r == 3:
            return Pow(I, Num(3)) if abs(n) > 3 else None
        return [ONE, I, MINUS_ONE][r]
    if _is_int(e) and isinstance(b, Mul):
        return _mul(Mul(*[_pow(f, e) for f in b.args]))
    if isinstance(b, Pow) and isinstance(b.exp, Num) and isinstance(e, Num) and (
            _is_int(e) or (isinstance(b.base, Num) and b.base.value > 0)):
        # (x^k)^n = x^(kn) for integer n; for a positive number base any rational power works
        return _pow(b.base, Num(b.exp.value * e.value))
    return None


def _fn(node: Fn) -> Expr:
    a = node.arg
    out = None
    if node.name in ("sin", "tan", "atan") and a == ZERO:
        out = ZERO
    elif node.name == "cos" and a == ZERO:
        out = ONE
    elif node.name == "exp" and a == ZERO:
        out = ONE
    elif node.name == "log" and a == ONE:
        out = ZERO
    elif node.name == "exp" and isinstance(a, Fn) and a.name == "log":
        out = a.arg
    elif node.name == "sin" and a == PI:
        out = ZERO
    elif node.name == "cos" and a == PI:
        out = MINUS_ONE
    elif node.name == "log" and a == ZERO:
        raise ZeroDivisionError("log(0) is undefined")
    return _record(node, out, "fn") if out is not None else node


# --------------------------------------------------------------------------------------------- builders and tools

def add(*xs):
    return canon(Add(*map(wrap, xs)))


def mul(*xs):
    return canon(Mul(*map(wrap, xs)))


def power(b, e):
    return canon(Pow(wrap(b), wrap(e)))


def fn(name, a):
    return canon(Fn(name, wrap(a)))


def sqrt(a):
    return power(a, HALF)


def free_symbols(e: Expr) -> set:
    if isinstance(e, Sym):
        return {e}
    out = set()
    for a in e.args:
        out |= free_symbols(a)
    return out


def subs(e: Expr, mapping: dict) -> Expr:
    """Substitute and re-canonicalize."""
    def go(x):
        if x in mapping:
            return wrap(mapping[x])
        if not x.args:
            return x
        return rebuild(x, [go(a) for a in x.args])

    return canon(go(e))


def evalf(e: Expr, env: dict | None = None) -> complex:
    """Numerical value (complex, principal branches) with symbols taken from env (name or Sym → number)."""
    env = {(k.name if isinstance(k, Sym) else k): v for k, v in (env or {}).items()}
    return _ev(e, env)


def _ev(e, env):
    t = type(e)
    if t is Num:
        return complex(e.value)
    if t is Sym:
        return complex(env[e.name])
    if t is Const:
        return 1j if e.name == "I" else complex(math.pi)
    if t is Add:
        return sum((_ev(a, env) for a in e.args), 0j)
    if t is Mul:
        out = 1 + 0j
        for a in e.args:
            out *= _ev(a, env)
        return out
    if t is Pow:
        b, x = _ev(e.base, env), _ev(e.exp, env)
        if isinstance(e.exp, Num) and e.exp.value.denominator == 1:
            n = int(e.exp.value)
            if b == 0 and n < 0:
                raise ZeroDivisionError
            return b**n
        if b == 0:
            return 0j
        return cmath.exp(x * cmath.log(b))
    v = _ev(e.arg, env)
    return {"sin": cmath.sin, "cos": cmath.cos, "tan": cmath.tan, "exp": cmath.exp, "log": cmath.log,
            "atan": cmath.atan}[e.name](v)


def is_number(e: Expr) -> bool:
    return not free_symbols(e)


def expand(e: Expr) -> Expr:
    """Multiply out products of sums and integer powers of sums and products."""
    e = canon(e)
    return canon(_expand(e))


def _times(a: Expr, b: Expr) -> Expr:
    """Product of two expanded expressions, distributing over sums."""
    ta = a.args if isinstance(a, Add) else (a,)
    tb = b.args if isinstance(b, Add) else (b,)
    return canon(Add(*[canon(Mul(u, v)) for u in ta for v in tb]))


def _expand(e):
    t = type(e)
    if t in (Num, Sym, Const):
        return e
    if t is Fn:
        return canon(Fn(e.name, _expand(e.arg)))
    if t is Add:
        return canon(Add(*[_expand(a) for a in e.args]))
    if t is Mul:
        out = ONE
        for p in e.args:
            out = _times(out, _expand(p))
        return out
    # Pow
    b = _expand(e.base)
    x = e.exp
    if isinstance(x, Num) and x.value.denominator == 1:
        n = int(x.value)
        if isinstance(b, Mul):
            return _expand(canon(Mul(*[Pow(f, x) for f in b.args])))
        if isinstance(b, Add) and n > 0:
            out, sq = ONE, b
            while n:
                if n & 1:
                    out = _times(out, sq)
                n >>= 1
                if n:
                    sq = _times(sq, sq)
            return out
    return canon(Pow(b, x))


def numer_denom(e: Expr):
    """Split a canonical expression into numerator and denominator factors (negative integer powers go down)."""
    e = canon(e)
    factors = e.args if isinstance(e, Mul) else (e,)
    num, den = [], []
    for f in factors:
        if isinstance(f, Num):
            num.append(Num(f.value.numerator))
            den.append(Num(f.value.denominator))
        elif isinstance(f, Pow) and isinstance(f.exp, Num) and f.exp.value < 0:
            den.append(canon(Pow(f.base, Num(-f.exp.value))))
        else:
            num.append(f)
    return canon(Mul(*num)) if num else ONE, canon(Mul(*den)) if den else ONE


def equal(a: Expr, b: Expr) -> bool:
    """Exact equality for polynomial and rational expressions: canonical form of a − b after expansion over a
    common denominator is zero."""
    from .rational import as_rational_multi

    d = canon(Add(a, Mul(MINUS_ONE, b)))
    if d == ZERO:
        return True
    r = as_rational_multi(d)
    if r is not None:
        return r[0] == ZERO
    return expand(d) == ZERO
