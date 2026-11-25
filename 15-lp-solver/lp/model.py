"""Linear programs in general form and their conversion to standard form.

Standard form is   minimize cᵀx  subject to  Ax = b, x ≥ 0.
Its Lagrangian dual is   maximize bᵀy  subject to  Aᵀy ≤ c   (see README, "The dual from the Lagrangian").

Every solver in this package works on standard form. `GeneralLP` lets problems be written the way they
come (≤, ≥ and = rows, bounds, maximization) and remembers how to map a standard-form solution back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

INF = float("inf")


def as_exact(values) -> np.ndarray:
    """An object array of Fractions. Floats are read through their decimal string, so 0.1 becomes 1/10."""
    arr = np.asarray(values, dtype=object)
    flat = [v if isinstance(v, Fraction) else Fraction(str(v)) if isinstance(v, float) else Fraction(v) for v in arr.ravel()]
    out = np.empty(arr.shape, dtype=object)
    out.ravel()[:] = flat
    return out


@dataclass
class StandardLP:
    """minimize cᵀx subject to Ax = b, x ≥ 0."""

    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    names: list[str] = field(default_factory=list)

    def __post_init__(self):
        m, n = self.A.shape
        if self.b.shape != (m,) or self.c.shape != (n,):
            raise ValueError(f"shapes don't match: A is {m}×{n}, b has {self.b.shape}, c has {self.c.shape}")
        if not self.names:
            self.names = [f"x{j + 1}" for j in range(n)]

    @property
    def shape(self):
        return self.A.shape

    def dual(self) -> "DualLP":
        return DualLP(self.A.T, self.c, self.b)

    def exact(self) -> "StandardLP":
        return StandardLP(as_exact(self.A), as_exact(self.b), as_exact(self.c), list(self.names))

    def floating(self) -> "StandardLP":
        f = lambda v: np.asarray(v, dtype=float)
        return StandardLP(f(self.A), f(self.b), f(self.c), list(self.names))


@dataclass
class DualLP:
    """maximize bᵀy subject to Aᵀy ≤ c (y free). Stored with the transposed matrix G = Aᵀ: Gy ≤ c."""

    G: np.ndarray
    c: np.ndarray
    b: np.ndarray


@dataclass
class GeneralLP:
    """
    minimize (or maximize) cᵀx  subject to  rows  aᵢᵀx  {≤, ≥, =}  bᵢ  and  lo ≤ x ≤ hi.

    lo may be −∞ and hi may be +∞. Defaults: x ≥ 0.
    """

    c: list
    A: list
    senses: list[str]
    b: list
    lo: list | None = None
    hi: list | None = None
    maximize: bool = False
    names: list[str] | None = None
    row_names: list[str] | None = None

    def to_standard(self, exact: bool = True) -> tuple[StandardLP, "Recovery"]:
        conv = as_exact if exact else (lambda v: np.asarray(v, dtype=float))
        A = conv(self.A)
        b = conv(self.b)
        c = conv(self.c)
        m, n = A.shape
        lo = list(self.lo) if self.lo is not None else [0] * n
        hi = list(self.hi) if self.hi is not None else [INF] * n
        zero = Fraction(0) if exact else 0.0
        one = Fraction(1) if exact else 1.0
        sign = -one if self.maximize else one
        names = self.names or [f"x{j + 1}" for j in range(n)]

        cols: list[np.ndarray] = []  # columns of the standard-form A
        cost: list = []
        col_names: list[str] = []
        # Each original variable is offset + Σ coef · (standard column).
        var_map: list[tuple[object, list[tuple[int, object]]]] = []
        extra_rows: list[tuple[int, object]] = []  # (standard column, upper bound) for boxed variables
        shift = np.array([zero] * m, dtype=object) if exact else np.zeros(m)
        obj_offset = zero

        for j in range(n):
            a = A[:, j]
            l, h = lo[j], hi[j]
            l_fin, h_fin = l not in (None, -INF), h not in (None, INF)
            if l_fin:
                l = conv([l])[0]
                shift = shift + a * l
                obj_offset += c[j] * l
                k = len(cols)
                cols.append(a)
                cost.append(sign * c[j])
                col_names.append(names[j])
                var_map.append((l, [(k, one)]))
                if h_fin:
                    extra_rows.append((k, conv([h])[0] - l))
            elif h_fin:  # x = h − x′
                h = conv([h])[0]
                shift = shift + a * h
                obj_offset += c[j] * h
                k = len(cols)
                cols.append(-a)
                cost.append(-sign * c[j])
                col_names.append(f"{names[j]}′")
                var_map.append((h, [(k, -one)]))
            else:  # free: x = x⁺ − x⁻
                k = len(cols)
                cols += [a, -a]
                cost += [sign * c[j], -sign * c[j]]
                col_names += [f"{names[j]}⁺", f"{names[j]}⁻"]
                var_map.append((zero, [(k, one), (k + 1, -one)]))

        n_struct = len(cols)
        rows_b = list(b - shift)
        row_list = [[col[i] for col in cols] for i in range(m)]
        # Slack or surplus for every inequality row.
        slack_of_row: dict[int, int] = {}
        for i, s in enumerate(self.senses):
            if s in ("<=", "≤", ">=", "≥"):
                k = len(cost)
                slack_of_row[i] = k
                for r in range(m):
                    row_list[r].append(zero)
                row_list[i][k] = one if s in ("<=", "≤") else -one
                cost.append(zero)
                col_names.append(f"s{i + 1}")
            elif s not in ("=", "=="):
                raise ValueError(f"unknown row sense {s!r}")
        # Upper bounds become rows x′ + t = h − l.
        for k, ub in extra_rows:
            width = len(cost) + 1
            for r in row_list:
                r.append(zero)
            new = [zero] * width
            new[k] = one
            new[-1] = one
            row_list.append(new)
            rows_b.append(ub)
            cost.append(zero)
            col_names.append(f"t[{col_names[k]}]")

        std = StandardLP(
            np.array(row_list, dtype=object if exact else float),
            np.array(rows_b, dtype=object if exact else float),
            np.array(cost, dtype=object if exact else float),
            col_names,
        )
        return std, Recovery(var_map, m, sign, obj_offset, n_struct)


@dataclass
class Recovery:
    """Maps a standard-form solution back to the variables and rows of the original GeneralLP."""

    var_map: list
    m: int
    sign: object
    obj_offset: object
    n_struct: int

    def x(self, x_std):
        return [off + sum(coef * x_std[k] for k, coef in terms) for off, terms in self.var_map]

    def duals(self, y_std):
        """Shadow price of each original row: d(optimal objective)/d bᵢ."""
        return [self.sign * y_std[i] for i in range(self.m)]

    def objective(self, z_std):
        return self.sign * z_std + self.obj_offset
