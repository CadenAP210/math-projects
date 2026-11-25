"""The problems the project is tested and demonstrated on."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .model import GeneralLP

DATA = Path(__file__).resolve().parent.parent / "data"


def klee_minty(n: int) -> GeneralLP:
    """
    Klee and Minty's (1972) squashed cube, in the form used by Chvátal:

        maximize  Σⱼ 2ⁿ⁻ʲ xⱼ
        s.t.      2 Σ_{j<i} 2^{i−j} xⱼ + xᵢ ≤ 5ⁱ   (i = 1..n),   x ≥ 0.

    Its feasible region is a deformed n-cube. Starting from the origin, the largest-coefficient rule visits all
    2ⁿ vertices, so it takes 2ⁿ − 1 pivots; the optimum is x = (0, …, 0, 5ⁿ).
    """
    A = [[(2 ** (i - j + 1) if j < i else 1 if j == i else 0) for j in range(1, n + 1)] for i in range(1, n + 1)]
    return GeneralLP(
        c=[2 ** (n - j) for j in range(1, n + 1)],
        A=A,
        senses=["<="] * n,
        b=[5**i for i in range(1, n + 1)],
        maximize=True,
        names=[f"x{j}" for j in range(1, n + 1)],
    )


def beale() -> GeneralLP:
    """
    Beale's (1955) degenerate example: with the largest-coefficient rule and lowest-index tie-breaking the simplex
    method returns to its starting basis after six pivots and cycles forever. Bland's rule solves it.
    Optimum −5/4 at x₄ = x₆ = 1, x₅ = x₇ = 0.
    """
    F = Fraction
    return GeneralLP(
        c=[F(-3, 4), 20, F(-1, 2), 6],
        A=[[F(1, 4), -8, -1, 9], [F(1, 2), -12, F(-1, 2), 3], [0, 0, 1, 0]],
        senses=["<=", "<=", "<="],
        b=[0, 0, 1],
        names=["x4", "x5", "x6", "x7"],
    )


def random_lp(m: int, n: int, seed: int, density: float = 1.0):
    """
    A random standard-form LP that is feasible and bounded by construction: pick x⁰ ≥ 0, y⁰ and s⁰ ≥ 0 with
    x⁰ᵀs⁰ = 0, then set b = Ax⁰ and c = Aᵀy⁰ + s⁰. (x⁰, y⁰) is then an optimal pair, though not necessarily the
    one a solver finds when the optimum is not unique.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    if density < 1:
        A *= rng.random((m, n)) < density
    basic = rng.permutation(n)[:m]
    x0 = np.zeros(n)
    x0[basic] = rng.random(m) + 0.1
    s0 = rng.random(n) + 0.1
    s0[basic] = 0
    y0 = rng.standard_normal(m)
    return A, A @ x0, A.T @ y0 + s0


def stigler() -> tuple[GeneralLP, dict]:
    """Stigler's 1939 diet: spend the fewest dollars a day on 77 foods while meeting 9 nutrient minimums.
    Each food's data are nutrients per dollar spent, so the variables are dollars per day."""
    d = json.loads((DATA / "stigler.json").read_text())
    N = [[f["per_dollar"][i] for f in d["foods"]] for i in range(len(d["nutrients"]))]
    lp = GeneralLP(
        c=[1] * len(d["foods"]),
        A=N,
        senses=[">="] * len(d["nutrients"]),
        b=[n["min"] for n in d["nutrients"]],
        names=[f["name"] for f in d["foods"]],
        row_names=[n["name"] for n in d["nutrients"]],
    )
    return lp, d


# Dantzig's transportation example (Linear Programming and Extensions, 1963, §3.3), the "trnsport" model
# that GAMS has shipped as its first example since 1988.
TRANSPORT = {
    "plants": ["Seattle", "San Diego"],
    "capacity": [350, 600],
    "markets": ["New York", "Chicago", "Topeka"],
    "demand": [325, 300, 275],
    "miles": [[2.5, 1.7, 1.8], [2.5, 1.8, 1.4]],  # thousands of miles
    "freight": 90,  # dollars per case per thousand miles
}


def transport_lp(data=TRANSPORT) -> GeneralLP:
    P, M = len(data["plants"]), len(data["markets"])
    F = Fraction
    cost = [F(str(data["miles"][i][j])) * data["freight"] / 1000 for i in range(P) for j in range(M)]  # k$ per case
    A, senses, b, rows = [], [], [], []
    for i in range(P):
        A.append([1 if k // M == i else 0 for k in range(P * M)])
        senses.append("<=")
        b.append(data["capacity"][i])
        rows.append(f"supply at {data['plants'][i]}")
    for j in range(M):
        A.append([1 if k % M == j else 0 for k in range(P * M)])
        senses.append(">=")
        b.append(data["demand"][j])
        rows.append(f"demand at {data['markets'][j]}")
    names = [f"{data['plants'][i]} → {data['markets'][j]}" for i in range(P) for j in range(M)]
    return GeneralLP(c=cost, A=A, senses=senses, b=b, names=names, row_names=rows)
