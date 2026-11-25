"""Read a linear program written the way it would be on paper.

    maximize 3x + 5y
    subject to
      x <= 4
      2y <= 12
      3x + 2y <= 18

Variables are ≥ 0 unless a line says otherwise: `x free`, `y <= 7`, `-2 <= z <= 3` and `x, y >= 0` are all
understood. Coefficients may be integers, decimals or fractions (3/4 x); every number is kept exact.
"""

from __future__ import annotations

import re
from fractions import Fraction

from .model import GeneralLP

_NUM = r"(?:\d+(?:\.\d*)?|\.\d+)(?:\s*/\s*\d+)?"
_TERM = re.compile(rf"^\s*(?P<num>{_NUM})?\s*\*?\s*(?P<var>[A-Za-z_][A-Za-z0-9_]*)?\s*$")
_REL = re.compile(r"(<=|>=|=<|=>|≤|≥|==|=|<|>)")


class ParseError(ValueError):
    def __init__(self, line_no: int, message: str):
        super().__init__(f"line {line_no}: {message}")
        self.line_no = line_no


def _number(text: str) -> Fraction:
    text = text.replace(" ", "")
    if "/" in text:
        p, q = text.split("/")
        if Fraction(q) == 0:
            raise ValueError("division by zero")
        return Fraction(p) / Fraction(q)
    return Fraction(text)


def _linear(expr: str, line_no: int) -> tuple[dict[str, Fraction], Fraction]:
    """Parse 'a x + b y − c' into ({x: a, y: b}, −c)."""
    expr = expr.replace("−", "-").replace("·", "*").strip()
    if not expr:
        raise ParseError(line_no, "an expression is missing")
    coefs: dict[str, Fraction] = {}
    const = Fraction(0)
    # Split on + and − that are not part of a number's exponent; a leading sign belongs to the first term.
    parts = re.findall(r"[+-]?[^+-]+", expr)
    if not parts or "".join(parts).replace(" ", "") != expr.replace(" ", ""):
        raise ParseError(line_no, f"can't read {expr!r}: check for a sign with nothing after it")
    for part in parts:
        sign = -1 if part.strip().startswith("-") else 1
        body = part.strip().lstrip("+-").strip()
        m = _TERM.match(body)
        if not m or (m.group("num") is None and m.group("var") is None):
            raise ParseError(line_no, f"can't read the term {part.strip()!r}")
        try:
            k = _number(m.group("num")) if m.group("num") else Fraction(1)
        except (ValueError, ZeroDivisionError):
            raise ParseError(line_no, f"can't read the number in {part.strip()!r}") from None
        if m.group("var"):
            v = m.group("var")
            coefs[v] = coefs.get(v, Fraction(0)) + sign * k
        else:
            const += sign * k
    return coefs, const


def _side(pieces, k):
    """One half of a range constraint 'a ≤ expr ≤ b', as text."""
    return f"{pieces[2 * k].strip()} {pieces[2 * k + 1]} {pieces[2 * k + 2].strip()}"


def parse(text: str) -> tuple[GeneralLP, list[str]]:
    """Returns the problem and, for each of its rows, the line of text it came from."""
    lines = [(i + 1, re.sub(r"(#|//).*$", "", ln).strip()) for i, ln in enumerate(text.splitlines())]
    lines = [(i, ln) for i, ln in lines if ln]
    if not lines:
        raise ParseError(1, "the problem is empty")
    no, first = lines[0]
    m = re.match(r"^(max(?:imize|imise)?|min(?:imize|imise)?)\b[:\s]*(.*)$", first, re.I)
    if not m:
        raise ParseError(no, "start with 'maximize' or 'minimize' and the objective")
    maximize = m.group(1).lower().startswith("max")
    obj, obj_const = _linear(m.group(2), no)

    rows: list[tuple[dict, str, Fraction, str]] = []
    lo: dict[str, Fraction | None] = {}
    hi: dict[str, Fraction | None] = {}
    free: set[str] = set()
    lowered: set[str] = set()
    seen: list[str] = list(obj)

    def note(vs):
        for v in vs:
            if v not in seen:
                seen.append(v)

    for no, ln in lines[1:]:
        if re.match(r"^(subject\s+to|s\.?\s*t\.?|such\s+that)[:\s]*$", ln, re.I):
            continue
        ln = re.sub(r"^(subject\s+to|s\.?\s*t\.?)[:\s]+", "", ln, flags=re.I)
        fm = re.match(r"^(?:free\s+)?([A-Za-z_][\w\s,]*?)\s+(?:is\s+|are\s+)?free$|^free\s+([A-Za-z_][\w\s,]*)$", ln, re.I)
        if fm:
            names = [v.strip() for v in (fm.group(1) or fm.group(2)).split(",") if v.strip()]
            free.update(names)
            note(names)
            continue
        pieces = _REL.split(ln)
        if len(pieces) == 3 and "," in pieces[0]:
            # 'x, y >= 0' style: the same bound for several variables
            names = [v.strip() for v in pieces[0].split(",")]
            rel = pieces[1]
            val = _linear(pieces[2], no)
            if val[0]:
                raise ParseError(no, "a list of variables can only be bounded by a number")
            for v in names:
                if not re.fullmatch(r"[A-Za-z_]\w*", v):
                    raise ParseError(no, f"{v!r} is not a variable name")
                (lo if rel in (">=", "=>", "≥", ">") else hi)[v] = val[1]
            note(names)
            continue
        if len(pieces) not in (3, 5):
            raise ParseError(no, "each constraint needs one relation (≤, ≥ or =), or two for a range")
        sides = [_linear(p, no) for p in pieces[0::2]]
        rels = [r.replace("=<", "<=").replace("=>", ">=").replace("≤", "<=").replace("≥", ">=").replace("==", "=") for r in pieces[1::2]]
        rels = ["<=" if r == "<" else ">=" if r == ">" else r for r in rels]
        for k, rel in enumerate(rels):
            (lc, lk), (rc, rk) = sides[k], sides[k + 1]
            coefs = {v: lc.get(v, 0) - rc.get(v, 0) for v in set(lc) | set(rc)}
            coefs = {v: a for v, a in coefs.items() if a != 0}
            rhs = rk - lk
            if not coefs:
                if (rel == "<=" and 0 > rhs) or (rel == ">=" and 0 < rhs) or (rel == "=" and rhs != 0):
                    raise ParseError(no, "this line has no variables and is false")
                continue
            note(coefs)
            if len(coefs) == 1 and rel != "=":
                (v, a), = coefs.items()
                bound = rhs / a
                upper = (rel == "<=") == (a > 0)
                if not upper:
                    # A typed lower bound replaces the default x ≥ 0; "x ≥ 0" itself needs no row.
                    lowered.add(v)
                    if bound == 0:
                        continue
            rows.append((coefs, rel, rhs, ln if len(rels) == 1 else _side(pieces, k)))
    names = seen
    if not names:
        raise ParseError(lines[0][0], "the problem has no variables")
    A = [[r[0].get(v, Fraction(0)) for v in names] for r in rows]
    lp = GeneralLP(
        c=[obj.get(v, Fraction(0)) for v in names],
        A=A if rows else [[Fraction(0)] * len(names)],
        senses=[r[1] for r in rows] if rows else ["<="],
        b=[r[2] for r in rows] if rows else [Fraction(0)],
        lo=[(-float("inf") if (v in free or v in lowered) and v not in lo else lo.get(v, Fraction(0))) for v in names],
        hi=[hi.get(v, float("inf")) for v in names],
        maximize=maximize,
        names=names,
        row_names=[r[3] for r in rows] if rows else ["0 ≤ 0"],
    )
    lp.objective_constant = obj_const
    return lp, lp.row_names
