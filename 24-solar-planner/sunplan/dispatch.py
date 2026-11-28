"""Battery scheduling as a linear program, one billing month at a time.

For each hour t of the month, with solar pv_t and house load ℓ_t known (kWh):

    variables      g_t grid import, e_t export, c_t battery charge, d_t discharge, s_t stored energy
    balance        pv_t + d_t + g_t = ℓ_t + c_t + e_t
    storage        s_t = s_{t−1} + η_c c_t − d_t / η_d          (round trip η_c η_d, 90% by default)
    limits         0 ≤ c_t, d_t ≤ P,   s_min ≤ s_t ≤ s_max,   0 ≤ e_t ≤ pv_t (only solar may be exported)
    end of month   s_T = s_0, so a month can't borrow energy from the next one

and the bill, which is convex and piecewise linear in the month's flows, becomes linear with a few monthly
variables:

    B = B₁ + B₂ ≥ Σ (g_t − e_t) − credit,  0 ≤ B₁ ≤ 1000      tiered energy charge  p₁ B₁ + p₂ B₂  (p₂ > p₁)
    N_on ≥ Σ_on (g_t − e_t),  N_on ≥ 0                          RTR-1 on-peak adder   a_on N_on
                                                                RTR-1 off-peak credit a_off Σ_off (g_t − e_t)

The off-peak credit a_off is negative, and the bill applies it to max(net off-peak kWh, 0). A negative
coefficient on a max(·, 0) is concave, which an LP can't express, so the LP uses the linear term instead. It
equals the real charge whenever the month's net off-peak use is positive and is larger otherwise, so the LP
minimizes an upper bound on the bill that is exact in the usual case (a Miami house uses far more at night and
on weekends than its panels export then). The exact bill is always recomputed from the flows afterwards. A wear
cost per kWh discharged stands in for battery degradation.

The interior-point method below is Mehrotra's predictor–corrector, as in project 15's lp.ipm. What is new is the
linear algebra. Each iteration solves the normal equations (A D Aᵀ) Δy = r. With rows ordered in time
(balance_t, storage_t, balance_{t+1}, …), hour t's variables touch only hour t's two rows and, for s_t, the
next hour's storage row. So A D Aᵀ is banded with half-bandwidth 2, apart from k ≤ 3 dense "border" rows for the
monthly billing totals and the end-of-month condition:

    M = [ H   Cᵀ ]      H banded (2T × 2T), C (k × 2T), K (k × k)
        [ C   K  ]

Banded Cholesky of H costs O(T) and the border is handled by its k × k Schur complement K − C H⁻¹ Cᵀ.
A month (T ≈ 744 hours, 3,700 variables) solves in about 25 iterations, against a dense factorization of a
1,500 × 1,500 matrix per iteration that would take 50 times longer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tariff import RS1, Tariff, local_fields, on_peak

BIG = 1e128


@dataclass
class Battery:
    capacity_kwh: float = 13.5
    power_kw: float = 5.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    soc_min: float = 0.10           # fraction of capacity kept in reserve
    soc_max: float = 1.0
    wear_per_kwh: float = 0.02      # $ per kWh discharged
    grid_charging: bool = True


@dataclass
class LP:
    """min cᵀx s.t. A x = b, 0 ≤ x ≤ u, with A in coordinate form and the time-banded row order."""
    rows: np.ndarray
    cols: np.ndarray
    vals: np.ndarray
    b: np.ndarray
    c: np.ndarray
    u: np.ndarray
    n_band: int                      # rows 0 … n_band−1 are banded in time, the rest are border rows
    index: dict = field(default_factory=dict)
    const: float = 0.0               # objective constant (base charge)

    @property
    def shape(self):
        return (len(self.b), len(self.c))

    def matvec(self, x):
        return np.bincount(self.rows, self.vals * x[self.cols], minlength=len(self.b))

    def rmatvec(self, y):
        return np.bincount(self.cols, self.vals * y[self.rows], minlength=len(self.c))

    def dense(self):
        A = np.zeros(self.shape)
        np.add.at(A, (self.rows, self.cols), self.vals)
        return A


def build_month(pv, load, onpeak, bat: Battery, tariff: Tariff, carry_in: float = 0.0, soc0: float | None = None) -> LP:
    pv, load = np.asarray(pv, float), np.asarray(load, float)
    T = len(pv)
    e_min = bat.soc_min * bat.capacity_kwh
    e_span = (bat.soc_max - bat.soc_min) * bat.capacity_kwh
    s0 = 0.5 * e_span if soc0 is None else soc0 - e_min  # shifted so 0 ≤ s′ ≤ span
    # Hourly variables, 5 per hour: g, e, c, d, s′ at columns 5t + 0..4.
    G, E, C, D, S = 0, 1, 2, 3, 4
    nh = 5 * T
    tou = tariff.tou
    netting = tariff.netting
    # Monthly variables.
    mv = ["B1", "B2", "sig1"] + (["Non", "sig2"] if tou else [])
    mcol = {name: nh + i for i, name in enumerate(mv)}
    n = nh + len(mv)
    r, cidx, v = [], [], []

    def put(row, col, val):
        r.append(row)
        cidx.append(col)
        v.append(val)

    t = np.arange(T)
    col = lambda k: 5 * t + k  # noqa: E731
    # Balance rows 2t: g − e − c + d = ℓ − pv.
    for k, a in ((G, 1.0), (E, -1.0), (C, -1.0), (D, 1.0)):
        r.append(2 * t)
        cidx.append(col(k))
        v.append(np.full(T, a))
    # Storage rows 2t+1: s′_t − s′_{t−1} − η_c c_t + d_t/η_d = (s0 at t = 0).
    r += [2 * t + 1, 2 * t[1:] + 1, 2 * t + 1, 2 * t + 1]
    cidx += [col(S), col(S)[:-1], col(C), col(D)]
    v += [np.ones(T), -np.ones(T - 1), np.full(T, -bat.eta_charge), np.full(T, 1.0 / bat.eta_discharge)]
    b = np.zeros(2 * T)
    b[0::2] = load - pv
    b[1] = s0
    rows = [np.concatenate(r)]
    cols = [np.concatenate(cidx)]
    vals = [np.concatenate(v)]
    border_b = []
    nb0 = 2 * T
    # End of month: s′_{T−1} = s0.
    rows.append(np.array([nb0]))
    cols.append(np.array([col(S)[-1]]))
    vals.append(np.array([1.0]))
    border_b.append(s0)
    # Billing: B1 + B2 − Σ g + Σ e − σ1 = −credit (σ1 lets B exceed the net when the month exports more).
    ones = np.ones(T)
    rb = nb0 + 1
    if netting:
        rows += [np.full(T, rb), np.full(T, rb), np.full(3, rb)]
        cols += [col(G), col(E), np.array([mcol["B1"], mcol["B2"], mcol["sig1"]])]
        vals += [-ones, ones, np.array([1.0, 1.0, -1.0])]
        border_b.append(-carry_in)
    else:
        # No netting: billed kWh is the import alone, and B = Σ g exactly.
        rows += [np.full(T, rb), np.full(3, rb)]
        cols += [col(G), np.array([mcol["B1"], mcol["B2"], mcol["sig1"]])]
        vals += [-ones, np.array([1.0, 1.0, -1.0])]
        border_b.append(0.0)
    if tou:
        on = np.asarray(onpeak, bool)
        to = t[on]
        r2 = nb0 + 2
        rows += [np.full(len(to), r2), np.full(len(to), r2), np.full(2, r2)]
        cols += [5 * to + G, 5 * to + E, np.array([mcol["Non"], mcol["sig2"]])]
        vals += [-np.ones(len(to)), np.ones(len(to)), np.array([1.0, -1.0])]
        border_b.append(0.0)
    u = np.full(n, np.inf)
    u[col(E)] = pv
    u[col(C)] = bat.power_kw if bat.capacity_kwh > 0 else 0.0
    u[col(D)] = bat.power_kw if bat.capacity_kwh > 0 else 0.0
    u[col(S)] = e_span
    if not bat.grid_charging:
        # Charge no faster than solar output: a simple bound that, with e ≤ pv, keeps grid energy out.
        u[col(C)] = np.minimum(u[col(C)], pv)
    u[mcol["B1"]] = tariff.tier_kwh
    cost = np.zeros(n)
    cost[col(D)] = bat.wear_per_kwh
    cost[col(C)] = 1e-6  # breaks ties so the battery doesn't charge and discharge in the same hour for nothing
    cost[mcol["B1"]] = tariff.tier1
    cost[mcol["B2"]] = tariff.tier2
    if not netting:
        cost[col(E)] = -tariff.export_rate
    if tou:
        cost[mcol["Non"]] = tariff.on_adder
        off = ~np.asarray(onpeak, bool)
        cost[5 * t[off] + G] += tariff.off_adder
        cost[5 * t[off] + E] -= tariff.off_adder
    lp = LP(np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64),
            np.concatenate(vals).astype(float), np.concatenate([b, border_b]), cost, u, 2 * T,
            index={"T": T, "hour": 5, "monthly": mcol, "e_min": e_min, "s0": s0},
            const=tariff.base)
    return lp


# ---------------------------------------------------------------- structured normal equations


class BandedNormal:
    """Factor and solve (A D Aᵀ) y = r for the month LP's structure: banded time block plus dense border."""

    def __init__(self, lp: LP, bandwidth: int = 2):
        self.lp = lp
        self.p = bandwidth
        m = len(lp.b)
        nb = lp.n_band
        # Every pair of nonzeros sharing a column contributes a_i a_j D_col to M_ij. List them once.
        order = np.argsort(lp.cols, kind="stable")
        rows, cols, vals = lp.rows[order], lp.cols[order], lp.vals[order]
        starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
        counts = np.diff(np.r_[starts, len(cols)])
        pi, pj, pv, pc = [], [], [], []
        for cnt in np.unique(counts):
            s = starts[counts == cnt]
            for a in range(cnt):
                for bb in range(cnt):
                    ia, ib = rows[s + a], rows[s + bb]
                    keep = ia >= ib  # lower triangle (and diagonal)
                    pi.append(ia[keep])
                    pj.append(ib[keep])
                    pv.append((vals[s + a] * vals[s + bb])[keep])
                    pc.append(cols[s + a][keep])
        pi, pj, pv, pc = map(np.concatenate, (pi, pj, pv, pc))
        band = (pi < nb) & (pj < nb)
        if np.any(pi[band] - pj[band] > bandwidth):
            raise ValueError("matrix is not banded as assumed")
        self.band_idx = (pi[band] - pj[band]) * nb + pj[band]   # band storage: offset × nb + column
        self.band_v, self.band_c = pv[band], pc[band]
        bord = (pi >= nb) & (pj < nb)
        self.k = m - nb
        self.c_idx = (pi[bord] - nb) * nb + pj[bord]
        self.c_v, self.c_c = pv[bord], pc[bord]
        bb2 = (pi >= nb) & (pj >= nb)
        self.k_i, self.k_j = pi[bb2] - nb, pj[bb2] - nb
        self.k_v, self.k_c = pv[bb2], pc[bb2]
        self.nb = nb
        self.fixed = 0

    def factor(self, d, reg: float = 1e-12):
        nb, p = self.nb, self.p
        band = np.bincount(self.band_idx, self.band_v * d[self.band_c], minlength=(p + 1) * nb).reshape(p + 1, nb)
        band[0] += reg
        self.L = _banded_cholesky(band)
        self.fixed = self.L[1]
        self.L = self.L[0]
        Cm = np.bincount(self.c_idx, self.c_v * d[self.c_c], minlength=self.k * nb).reshape(self.k, nb)
        K = np.zeros((self.k, self.k))
        np.add.at(K, (self.k_i, self.k_j), self.k_v * d[self.k_c])
        K = K + np.tril(K, -1).T + reg * np.eye(self.k)
        self.C = Cm
        self.HinvCt = _banded_solve(self.L, Cm.T.copy())
        S = K - Cm @ self.HinvCt
        S = 0.5 * (S + S.T)
        # Same safeguard on the small Schur complement: near the optimum roundoff can leave it slightly
        # indefinite, and the offending direction is one the solution doesn't move in.
        self.S_chol = _dense_cholesky(S)

    def solve(self, rhs):
        nb = self.nb
        r1, r2 = rhs[:nb], rhs[nb:]
        z1 = _banded_solve(self.L, r1[:, None].copy())[:, 0]
        y2 = _tri_solve(self.S_chol, r2 - self.C @ z1)
        y1 = z1 - self.HinvCt @ y2
        return np.concatenate([y1, y2])


def _dense_cholesky(S: np.ndarray, rel_tol: float = 1e-14) -> np.ndarray:
    k = S.shape[0]
    L = np.zeros_like(S)
    tol = rel_tol * max(float(np.abs(np.diag(S)).max()), 1e-300)
    for j in range(k):
        d = S[j, j] - L[j, :j] @ L[j, :j]
        if not d > tol:
            d = BIG
        L[j, j] = np.sqrt(d)
        for i in range(j + 1, k):
            L[i, j] = (S[i, j] - L[i, :j] @ L[j, :j]) / L[j, j]
    return L


def _tri_solve(L: np.ndarray, r: np.ndarray) -> np.ndarray:
    k = len(r)
    y = np.array(r, dtype=float)
    for i in range(k):
        y[i] = (y[i] - L[i, :i] @ y[:i]) / L[i, i]
    for i in range(k - 1, -1, -1):
        y[i] = (y[i] - L[i + 1 :, i] @ y[i + 1 :]) / L[i, i]
    return y


def _banded_cholesky(band: np.ndarray, rel_tol: float = 1e-14):
    """Cholesky of a symmetric banded matrix stored by diagonals (band[q, j] = M[j+q, j]), in O(n p²).
    Tiny or negative pivots are replaced by 10¹²⁸ (S. Wright's safeguard), which zeroes that component."""
    p1, n = band.shape
    p = p1 - 1
    Lb = np.zeros((p1, n))
    tol = rel_tol * max(float(np.abs(band[0]).max()), 1e-300)
    fixed = 0
    # Scalar loop over columns; each step touches at most p² entries. Python floats are faster than tiny
    # NumPy slices here.
    diag = band[0].tolist()
    sub = [band[q].tolist() for q in range(p1)]
    L = [[0.0] * n for _ in range(p1)]
    for j in range(n):
        s = diag[j]
        for q in range(1, p1):
            if j - q >= 0:
                lv = L[q][j - q]
                s -= lv * lv
        if not s > tol:
            s = BIG
            fixed += 1
        dj = s**0.5
        L[0][j] = dj
        for q in range(1, p1):
            i = j + q
            if i >= n:
                break
            s2 = sub[q][j]
            # M[i, j] − Σ_k L[i, k] L[j, k] over k < j within the band.
            for r_ in range(1, p1 - q):
                k = j - r_
                if k < 0:
                    break
                s2 -= L[q + r_][k] * L[r_][k]
            L[q][j] = s2 / dj
    for q in range(p1):
        Lb[q] = L[q]
    return Lb, fixed


def _banded_solve(Lb: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Solve L Lᵀ X = B for banded L (several right-hand sides at once)."""
    p1, n = Lb.shape
    X = B.astype(float)
    for i in range(n):
        for q in range(1, p1):
            if i - q >= 0:
                X[i] -= Lb[q, i - q] * X[i - q]
        X[i] /= Lb[0, i]
    for i in range(n - 1, -1, -1):
        for q in range(1, p1):
            if i + q < n:
                X[i] -= Lb[q, i] * X[i + q]
        X[i] /= Lb[0, i]
    return X


# ---------------------------------------------------------------- interior point


@dataclass
class Result:
    status: str
    x: np.ndarray
    y: np.ndarray
    objective: float
    iterations: int
    history: list


def ipm(lp: LP, tol: float = 1e-8, max_iter: int = 80, solver=None, accept: float = 1e-6) -> Result:
    """Mehrotra predictor–corrector for min cᵀx, Ax = b, 0 ≤ x ≤ u (same method as project 15's lp.ipm,
    with the normal equations solved by BandedNormal).

    On degenerate months the duality measure can collapse to rounding level while the primal residual is
    still a little above tol; past that point the normal equations are so ill-conditioned that further steps
    only make the iterate worse. So the best iterate seen is kept, the loop stops once μ has underflowed, and
    that iterate is returned as optimal if its scaled residuals and gap are all below `accept`."""
    m, n = lp.shape
    b, c, u = lp.b, lp.c, lp.u
    bnd = np.isfinite(u)
    ub = np.where(bnd, u, 0.0)
    ns = solver or BandedNormal(lp)
    # Start: x in the middle of its box (or 1 if unbounded), slacks and duals 1.
    x = np.where(bnd, 0.5 * ub, 1.0)
    x = np.where(bnd & (ub <= 0), 0.0, x)
    fixed0 = bnd & (ub <= 1e-12)  # variables forced to zero (e.g. export with no sun)
    x[fixed0] = 0.0
    w = np.where(bnd, ub - x, 1.0)
    s = np.ones(n)
    z = np.where(bnd, 1.0, 0.0)
    lam = np.zeros(m)
    # Fixed-at-zero variables would make X⁻¹S blow up; drop them from the problem instead.
    live = ~fixed0
    x[~live], w[~live], s[~live], z[~live] = 0.0, 0.0, 1.0, 0.0
    hist = []
    nrm_b = 1 + np.abs(b).max()
    nrm_c = 1 + np.abs(c).max()
    best = (np.inf, None)
    for k in range(max_iter):
        rp = b - lp.matvec(x)
        rd = c - lp.rmatvec(lam) - s + z
        rd[~live] = 0.0
        ru = np.where(bnd & live, ub - x - w, 0.0)
        bl = bnd & live
        mu = (x[live] @ s[live] + w[bl] @ z[bl]) / (live.sum() + bl.sum())
        pobj = c @ x
        dobj = b @ lam - ub[bl] @ z[bl]
        hist.append((k, mu, float(np.abs(rp).max()), float(np.abs(rd).max()), pobj, dobj))
        merit = max(np.abs(rp).max() / nrm_b, np.abs(rd).max() / nrm_c, abs(pobj - dobj) / (1 + abs(pobj)))
        if merit < tol:
            return Result("optimal", x, lam, pobj + lp.const, k, hist)
        if merit < best[0]:
            best = (merit, (x.copy(), lam.copy(), pobj, k))
        if mu < 1e-14 * (1 + abs(pobj)) / n:
            break
        # H = X⁻¹S + W⁻¹Z on live variables; D = H⁻¹.
        xs = np.where(live, x, 1.0)
        ws = np.where(bl, w, 1.0)
        h = np.where(live, s / xs, 1.0) + np.where(bl, z / ws, 0.0)
        d = np.where(live, 1.0 / h, 0.0)
        ns.factor(d)

        def direction(rxs, rwz):
            # Eliminate: Δs = X⁻¹(rxs − S Δx), Δw = ru − Δx, Δz = W⁻¹(rwz − Z Δw).
            rhs_x = rd - np.where(live, rxs / xs, 0.0) + np.where(bl, (rwz - z * ru) / ws, 0.0)
            dlam = ns.solve(rp + lp.matvec(d * rhs_x))
            dx = d * (lp.rmatvec(dlam) - rhs_x)
            dx[~live] = 0.0
            ds = np.where(live, (rxs - s * dx) / xs, 0.0)
            dw = np.where(bl, ru - dx, 0.0)
            dz = np.where(bl, (rwz - z * dw) / ws, 0.0)
            return dx, dlam, ds, dw, dz

        def step(v, dv, mask):
            neg = mask & (dv < 0)
            return min(1.0, float(np.min(-v[neg] / dv[neg]))) if neg.any() else 1.0

        # Predictor (affine scaling).
        dx, dl, ds, dw, dz = direction(-x * s * live, -w * z * bl)
        ap = min(step(x, dx, live), step(w, dw, bl))
        ad = min(step(s, ds, live), step(z, dz, bl))
        mu_aff = (((x + ap * dx) @ ((s + ad * ds) * live)) + ((w + ap * dw) @ ((z + ad * dz) * bl))) / (live.sum() + bl.sum())
        sigma = (mu_aff / mu) ** 3
        # Corrector.
        dx, dl, ds, dw, dz = direction((sigma * mu - x * s - dx * ds) * live, (sigma * mu - w * z - dw * dz) * bl)
        ap = 0.995 * min(step(x, dx, live), step(w, dw, bl))
        ad = 0.995 * min(step(s, ds, live), step(z, dz, bl))
        ap, ad = min(ap, 1.0), min(ad, 1.0)
        x = x + ap * dx
        w = w + ap * dw
        lam = lam + ad * dl
        s = s + ad * ds
        z = z + ad * dz
    if best[0] < accept:
        bx, blam, bobj, bk = best[1]
        return Result("optimal", bx, blam, bobj + lp.const, len(hist) - 1, hist)
    return Result("iteration_limit", x, lam, c @ x + lp.const, len(hist) - 1, hist)


# ---------------------------------------------------------------- a year, month by month


def unpack(lp: LP, x: np.ndarray) -> dict[str, np.ndarray]:
    T = lp.index["T"]
    h = x[: 5 * T].reshape(T, 5)
    return {"grid": h[:, 0], "export": h[:, 1], "charge": h[:, 2], "discharge": h[:, 3],
            "soc": h[:, 4] + lp.index["e_min"]}


def run_year(unix, pv, load, bat: Battery, tariff: Tariff = RS1, solver: str = "ipm", soc0_frac: float = 0.5) -> dict:
    """Optimal dispatch for every month in the series, carrying net-metering credit between months.
    Returns hourly flows and the per-month LP objectives. solver = "ipm" (this module) or "highs" (SciPy,
    for cross-checks)."""
    f = local_fields(unix)
    on = on_peak(unix) if tariff.tou else np.zeros(len(unix), bool)
    out = {k: np.zeros(len(unix)) for k in ("grid", "export", "charge", "discharge", "soc")}
    carry = 0.0
    objs, iters = [], []
    soc0 = bat.soc_min * bat.capacity_kwh + soc0_frac * (bat.soc_max - bat.soc_min) * bat.capacity_kwh
    for key in np.unique(f["month_key"]):
        m = f["month_key"] == key
        lp = build_month(pv[m], load[m], on[m], bat, tariff, carry_in=carry, soc0=soc0)
        if solver == "highs":
            res = solve_highs(lp)
        else:
            res = ipm(lp)
            if res.status != "optimal":
                raise RuntimeError(f"month {key}: {res.status}")
        flows = unpack(lp, res.x)
        for k in out:
            out[k][m] = flows[k]
        # Credit carried out = σ1 when the month's export exceeded import plus credit.
        net = flows["grid"].sum() - flows["export"].sum()
        carry = max(carry - net, 0.0) if tariff.netting else 0.0
        if int(key % 12) == 11:
            carry = 0.0  # paid out at the year-end rate
        objs.append(res.objective)
        iters.append(res.iterations)
    out["objective"] = np.array(objs)
    out["iterations"] = np.array(iters)
    return out


def solve_highs(lp: LP) -> Result:
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    A = coo_matrix((lp.vals, (lp.rows, lp.cols)), shape=lp.shape).tocsr()
    bounds = np.column_stack([np.zeros(len(lp.c)), np.where(np.isfinite(lp.u), lp.u, np.inf)])
    r = linprog(lp.c, A_eq=A, b_eq=lp.b, bounds=bounds, method="highs")
    if r.status != 0:
        raise RuntimeError(r.message)
    return Result("optimal", r.x, -r.eqlin.marginals, r.fun + lp.const, r.nit, [])
