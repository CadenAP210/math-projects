"""Endpoints the page calls inside Pyodide. Every result is JSON."""

from __future__ import annotations

import json
import time

from cas import expr as E
from cas import ops
from cas.expr import Add, Const, Fn, Mul, Num, Pow, Sym, canon, measure
from cas.printing import latex

OPS = {
    "simplify": lambda a, b, var, point, order: ops.simplify(a),
    "diff": lambda a, b, var, point, order: ops.derivative(a, var),
    "integrate": lambda a, b, var, point, order: ops.antiderivative(a, var),
    "factor": lambda a, b, var, point, order: ops.factorize(a, var),
    "solve": lambda a, b, var, point, order: ops.solve(a, var),
    "series": lambda a, b, var, point, order: ops.series(a, var, point or "0", int(order or 6)),
    "apart": lambda a, b, var, point, order: ops.partial_fractions(a, var),
    "gcd": lambda a, b, var, point, order: ops.gcd(a, b, var),
    "system": lambda a, b, var, point, order: ops.system(a, var, order if order in ("lex", "grlex", "grevlex") else "lex"),
}


def warm() -> dict:
    ops.antiderivative("(2x+3)/((x-1)^2(x^2+1))")
    ops.solve("x^3-2=0")
    return {"ok": True}


def run(op: str, a: str = "", b: str = "", var: str = "", point: str = "", order: str = "") -> dict:
    t = time.perf_counter()
    try:
        out = OPS[op](a, b, var, point, order)
    except (ValueError, ZeroDivisionError) as err:
        return {"error": str(err)}
    except RecursionError:
        return {"error": "That expression is too deeply nested for this engine."}
    out["ms"] = round(1000 * (time.perf_counter() - t), 1)
    return out


LABEL = {Add: "+", Mul: "×", Pow: "^"}


def _tree(e, budget):
    if budget[0] <= 0:
        return {"label": "…", "kids": []}
    budget[0] -= 1
    t = type(e)
    if t is Num:
        v = e.value
        return {"label": str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}", "kind": "num",
                "kids": []}
    if t is Sym:
        return {"label": e.name, "kind": "sym", "kids": []}
    if t is Const:
        return {"label": "i" if e.name == "I" else "π", "kind": "sym", "kids": []}
    if t is Fn:
        return {"label": e.name, "kind": "fn", "kids": [_tree(e.arg, budget)]}
    return {"label": LABEL[t], "kind": "op", "kids": [_tree(a, budget) for a in e.args]}


def rewrite(a: str) -> dict:
    """The raw tree, the canonical tree, and every rule application with μ before and after."""
    raw = ops.parse_raw(a)
    E._Checker.log = []
    try:
        out = canon(raw, check_measure=True)
    except ZeroDivisionError as err:
        return {"error": str(err)}
    log = []
    for rule, before, after in E._Checker.log:
        b = E._sorted_node(before)
        if b == after:
            continue
        log.append({"rule": rule, "before": latex(before), "after": latex(after),
                    "mu0": list(measure(b)), "mu1": list(measure(after))})
    return {"raw": _tree(raw, [80]), "canon": _tree(out, [80]), "mu_raw": list(measure(raw)),
            "mu_canon": list(measure(out)), "log": log, "raw_tex": latex(raw), "canon_tex": latex(out)}


ENDPOINTS = {"warm": warm, "run": run, "rewrite": rewrite}


def dispatch(fn: str, args_json: str) -> str:
    return json.dumps(ENDPOINTS[fn](**json.loads(args_json)))
