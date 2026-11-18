"""Gradient-check every operator and write the table to results/gradcheck.md.

Run from the project root:  python3 scripts/gradcheck_table.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from autodiff import Tensor  # noqa: E402
from autodiff.gradcheck import gradcheck  # noqa: E402
from autodiff.nn import cross_entropy  # noqa: E402

rng = np.random.default_rng(0)


def u(*shape, low=-1.0, high=1.0):
    return rng.uniform(low, high, size=shape)


def away_from_zero(x):
    return np.where(np.abs(x) < 0.05, 0.5, x)


labels = rng.integers(0, 5, size=6)
CASES = [
    ("a + b", lambda a, b: (a + b).sum(), [u(3, 4), u(3, 4)]),
    ("a − b", lambda a, b: (a - b).sum(), [u(3, 4), u(3, 4)]),
    ("a × b", lambda a, b: (a * b).sum(), [u(3, 4), u(3, 4)]),
    ("a ÷ b", lambda a, b: (a / b).sum(), [u(3, 4), u(3, 4, low=0.5, high=2.0)]),
    ("a³", lambda a: (a**3).sum(), [u(3, 4)]),
    ("exp(a)", lambda a: a.exp().sum(), [u(3, 4)]),
    ("log(a)", lambda a: a.log().sum(), [u(3, 4, low=0.5, high=2.0)]),
    ("tanh(a)", lambda a: a.tanh().sum(), [u(3, 4)]),
    ("relu(a)", lambda a: a.relu().sum(), [away_from_zero(u(3, 4))]),
    ("A @ B", lambda a, b: (a @ b).sum(), [u(3, 4), u(4, 5)]),
    ("Aᵀ @ B", lambda a, b: (a.T @ b).sum(), [u(4, 3), u(4, 2)]),
    ("sum over axis", lambda a: (a.sum(axis=0) ** 2).sum(), [u(3, 4)]),
    ("mean (keepdims)", lambda a: (a.mean(axis=1, keepdims=True) * a).sum(), [u(3, 4)]),
    ("reshape", lambda a: (a.reshape(6, 2) ** 2).sum(), [u(3, 4)]),
    ("x + bias (broadcast)", lambda x, b: ((x + b) ** 2).sum(), [u(8, 5), u(5)]),
    ("softmax cross-entropy", lambda z: cross_entropy(z, labels), [rng.normal(size=(6, 5))]),
    ("tanh(A@B) · exp(A@B)", lambda a, b: ((a @ b).tanh() * (a @ b).exp()).mean(), [u(3, 4), u(4, 2)]),
]


def main() -> None:
    rows = ["| Operator | Max error | Pass (< 1e-6) |", "|---|---|---|"]
    worst = 0.0
    for name, fn, inputs in CASES:
        err = gradcheck(fn, inputs)
        worst = max(worst, err)
        rows.append(f"| `{name}` | {err:.1e} | {'✅' if err < 1e-6 else '❌'} |")
    table = "\n".join(rows)
    print(table)
    print(f"\nworst: {worst:.1e}")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "gradcheck.md").write_text(table + "\n")


if __name__ == "__main__":
    main()
