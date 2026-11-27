"""(Seasonal) ARIMA with regressors, fitted by exact maximum likelihood through a Kalman filter.

The model is
    δ(B) (y_t − x_t'β) = w_t,     φ(B) Φ(B^s) w_t = θ(B) Θ(B^s) e_t,     e_t ~ N(0, σ²)
with δ(B) = (1 − B)^d (1 − B^s)^D the differencing. The ARMA part is put in Harvey's state-space form

    w_t = Z α_t,     α_{t+1} = T α_t + R e_{t+1},     Z = (1, 0, …, 0),

where T has the r = max(p*, q* + 1) AR coefficients down its first column and ones on the superdiagonal, and
R = (1, θ_1, …, θ_{r−1})'. The filter starts from the stationary distribution (P_0 solves P = T P T' + R R',
found by doubling). σ² and β are concentrated out of the likelihood: the filter's gains do not depend on the
data, so one pass filters y and every regressor column at once and β is the GLS estimate from the innovations.

Parameters are kept stationary and invertible by mapping unconstrained values through tanh to partial
autocorrelations and then to coefficients with the Durbin–Levinson recursion (Monahan, 1984).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import ar as AR
from . import optim

LOG2PI = math.log(2 * math.pi)
Z = {0.80: 1.2815515655446004, 0.95: 1.959963984540054}


@dataclass(frozen=True)
class Order:
    p: int = 1
    d: int = 0
    q: int = 0
    P: int = 0
    D: int = 0
    Q: int = 0
    s: int = 0

    @property
    def nparams(self) -> int:
        return self.p + self.q + self.P + self.Q

    def label(self) -> str:
        core = f"ARIMA({self.p},{self.d},{self.q})"
        return core + (f"({self.P},{self.D},{self.Q})[{self.s}]" if self.s and (self.P or self.D or self.Q) else "")


# ---------------------------------------------------------------- parameter maps
def pacf_to_ar(u: np.ndarray) -> np.ndarray:
    """Unconstrained values → partial autocorrelations in (−1, 1) → coefficients of a stationary AR polynomial."""
    # |u| ≤ 7 keeps every partial autocorrelation at most 1 − 2e−6 away from ±1, so the polynomial stays strictly
    # stationary in floating point and the covariance doubling cannot blow up during a wild line-search step
    r = np.tanh(np.clip(np.asarray(u, float), -7.0, 7.0))
    phi = np.zeros(0)
    for k, a in enumerate(r):
        phi = np.r_[phi - a * phi[::-1], a] if k else np.array([a])
    return phi


def ar_to_pacf(phi: np.ndarray) -> np.ndarray:
    """Inverse of pacf_to_ar (step-down recursion), for starting values."""
    phi = np.asarray(phi, float).copy()
    p = len(phi)
    r = np.zeros(p)
    for k in range(p, 0, -1):
        a = phi[k - 1]
        if abs(a) >= 1:
            a = math.copysign(0.99, a)
        r[k - 1] = a
        if k > 1:
            phi = (phi[: k - 1] + a * phi[k - 2 :: -1]) / (1 - a * a)
    return np.arctanh(np.clip(r, -0.99, 0.99))


def polymul_lag(a: np.ndarray, b: np.ndarray, s: int, sign: float) -> np.ndarray:
    """Coefficients c of (1 + sign Σa_i B^i)(1 + sign Σb_j B^{sj}) = 1 + sign Σ c_k B^k."""
    pa = np.r_[1.0, sign * np.asarray(a, float)]
    pb = np.zeros(s * len(b) + 1)
    pb[0] = 1.0
    for j, v in enumerate(b, 1):
        pb[s * j] = sign * v
    c = np.convolve(pa, pb)[1:]
    return sign * c


def expand(order: Order, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained parameter vector → full AR coefficients φ* and MA coefficients θ* (seasonal factors multiplied in)."""
    p, q, P, Q = order.p, order.q, order.P, order.Q
    i = 0
    phi = pacf_to_ar(u[i : i + p]); i += p
    theta = -pacf_to_ar(u[i : i + q]); i += q
    Phi = pacf_to_ar(u[i : i + P]); i += P
    Theta = -pacf_to_ar(u[i : i + Q]); i += Q
    full_ar = polymul_lag(phi, Phi, order.s, -1.0) if P else phi
    full_ma = polymul_lag(theta, Theta, order.s, 1.0) if Q else theta
    return full_ar, full_ma


def diff_poly(order: Order) -> np.ndarray:
    """δ_1..δ_k with (1 − B)^d (1 − B^s)^D = 1 − Σ δ_i B^i."""
    c = np.array([1.0])
    for _ in range(order.d):
        c = np.convolve(c, [1.0, -1.0])
    for _ in range(order.D):
        seas = np.zeros(order.s + 1)
        seas[0], seas[-1] = 1.0, -1.0
        c = np.convolve(c, seas)
    return -c[1:]


def apply_diff(x: np.ndarray, order: Order) -> np.ndarray:
    x = np.asarray(x, float)
    for _ in range(order.d):
        x = x[1:] - x[:-1]
    for _ in range(order.D):
        x = x[order.s :] - x[: -order.s]
    return x


# ---------------------------------------------------------------- state space and Kalman filter
def system(phi: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = max(len(phi), len(theta) + 1, 1)
    T = np.zeros((r, r))
    T[: len(phi), 0] = phi
    T[np.arange(r - 1), np.arange(1, r)] = 1.0
    R = np.zeros(r)
    R[0] = 1.0
    R[1 : len(theta) + 1] = theta
    return T, R


def stationary_cov(T: np.ndarray, Q: np.ndarray, tol: float = 1e-12, maxit: int = 60) -> np.ndarray:
    """Solve P = T P T' + Q by doubling: P = Σ_k T^k Q T'^k, summed 2^j terms at a time."""
    P, A = Q.copy(), T.copy()
    for _ in range(maxit):
        inc = A @ P @ A.T
        P = P + inc
        if np.max(np.abs(inc)) < tol * max(1.0, np.max(np.abs(P))):
            break
        A = A @ A
    return P


@dataclass
class Filtered:
    v: np.ndarray  # innovations, shape (n, c): column 0 is y, the rest are regressors
    F: np.ndarray  # innovation variances (σ² = 1 units)
    a: np.ndarray  # predicted state for time n (one past the data), shape (r, c)
    P: np.ndarray  # its covariance (σ² = 1 units)


def kalman(Y: np.ndarray, T: np.ndarray, R: np.ndarray, tol: float = 1e-10) -> Filtered:
    """Filter the columns of Y (n × c) with the same gains. Once P stops changing the gain is frozen."""
    n, c = Y.shape
    r = T.shape[0]
    RR = np.outer(R, R)
    P = stationary_cov(T, RR)
    a = np.zeros((r, c))
    V = np.empty((n, c))
    F = np.empty(n)
    steady = False
    K = None
    t = 0
    while t < n:
        f = P[0, 0]
        v = Y[t] - a[0]
        V[t], F[t] = v, f
        if not steady:
            k = (T @ P[:, 0]) / f
            Pn = T @ P @ T.T + RR - f * np.outer(k, k)
            # compare with F one full state length back: a seasonal model's F can sit still for a whole season
            # before it moves again, so consecutive values agreeing proves nothing
            if t >= 2 * r and abs(Pn[0, 0] - F[t - r + 1]) < tol and abs(f - F[t - r]) < tol:
                steady, K = True, k
            P = Pn
        else:
            k = K
        a = T @ a + np.outer(k, v)
        t += 1
        if steady:
            break
    if steady and t < n:
        # constant gain from here on; the companion structure makes T a cheap: shift up and add φ a_0
        phi = T[:, 0]
        f = P[0, 0]
        F[t:] = f
        for t in range(t, n):
            v = Y[t] - a[0]
            V[t] = v
            a0 = a[0].copy()
            a[:-1] = a[1:]
            a[-1] = 0.0
            a += np.outer(phi, a0) + np.outer(K, v)
    return Filtered(V, F, a, P)


@dataclass
class ARIMAFit:
    order: Order
    u: np.ndarray
    phi: np.ndarray
    theta: np.ndarray
    beta: np.ndarray
    sigma2: float
    loglik: float
    n: int
    nobs_used: int
    filt: Filtered = field(repr=False)
    converged: bool = True
    nfev: int = 0

    @property
    def k(self) -> int:
        return self.order.nparams + len(self.beta) + 1

    @property
    def aic(self) -> float:
        return -2 * self.loglik + 2 * self.k

    @property
    def bic(self) -> float:
        return -2 * self.loglik + math.log(self.nobs_used) * self.k

    def innovations(self) -> np.ndarray:
        """Standardised one-step innovations of y after the regression, v_t / sqrt(F_t)."""
        v = self.filt.v[:, 0] - (self.filt.v[:, 1:] @ self.beta if len(self.beta) else 0.0)
        return v / np.sqrt(self.filt.F)


def _design(y, X, order: Order, mean: bool):
    y = np.asarray(y, float)
    cols = [] if X is None else [np.asarray(X, float).reshape(len(y), -1)]
    if mean and order.d == 0 and order.D == 0:
        cols.insert(0, np.ones((len(y), 1)))
    Xm = np.hstack(cols) if cols else np.zeros((len(y), 0))
    return y, Xm


def concentrated(order: Order, u: np.ndarray, W: np.ndarray) -> tuple[float, np.ndarray, float, Filtered]:
    """Profile log-likelihood with β and σ² concentrated out. W = [differenced y | differenced regressors]."""
    phi, theta = expand(order, u)
    T, R = system(phi, theta)
    fl = kalman(W, T, R)
    w = 1 / fl.F
    vy, vx = fl.v[:, 0], fl.v[:, 1:]
    if vx.shape[1]:
        A = (vx * w[:, None]).T @ vx
        b = (vx * w[:, None]).T @ vy
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
            return -math.inf, np.zeros(vx.shape[1]), math.nan, fl
        # lstsq rather than solve: a window can leave a regressor identically zero (no holiday in it, no hour
        # cold enough to need heating), and that coefficient is then simply set to 0
        beta = np.linalg.lstsq(A, b, rcond=None)[0]
        e = vy - vx @ beta
    else:
        beta, e = np.zeros(0), vy
    n = len(vy)
    s2 = float(np.sum(e * e * w)) / n
    if not (np.all(fl.F > 0) and s2 > 0 and np.isfinite(s2)):
        return -math.inf, beta, s2, fl  # numerically lost (parameters at the edge); the line search backs off
    ll = -0.5 * (n * (LOG2PI + math.log(s2) + 1) + float(np.sum(np.log(fl.F))))
    return ll, beta, s2, fl


def fit(y, order: Order, X=None, mean: bool = True, start: np.ndarray | None = None, maxiter: int = 100) -> ARIMAFit:
    y, Xm = _design(y, X, order, mean)
    W = np.column_stack([apply_diff(y, order)] + [apply_diff(Xm[:, j], order) for j in range(Xm.shape[1])])
    k = order.nparams
    if start is None:
        u0 = np.zeros(k)
        if order.p:  # AR part from Yule–Walker on the differenced, regression-free series
            resid = W[:, 0] - (W[:, 1:] @ np.linalg.lstsq(W[:, 1:], W[:, 0], rcond=None)[0] if W.shape[1] > 1 else 0)
            u0[: order.p] = ar_to_pacf(AR.yule_walker(resid, order.p).phi)
        u0 = np.where(np.abs(u0) < 1e-3, 0.1, u0)
    else:
        u0 = np.asarray(start, float)
    if k:
        res = optim.bfgs(lambda u: -concentrated(order, u, W)[0], u0, gtol=1e-4, maxiter=maxiter)
        u, nfev, ok = res.x, res.nfev, res.converged
    else:
        u, nfev, ok = u0, 1, True
    ll, beta, s2, fl = concentrated(order, u, W)
    phi, theta = expand(order, u)
    return ARIMAFit(order, u, phi, theta, beta, s2, ll, len(y), len(W), fl, ok, nfev)


def refilter(model: ARIMAFit, y, X=None, mean: bool = True) -> ARIMAFit:
    """Same parameters (including β), new data: the state at the end of y, for forecasting from there."""
    order = model.order
    y, Xm = _design(y, X, order, mean)
    W = np.column_stack([apply_diff(y, order)] + [apply_diff(Xm[:, j], order) for j in range(Xm.shape[1])])
    T, R = system(model.phi, model.theta)
    fl = kalman(W, T, R)
    return ARIMAFit(order, model.u, model.phi, model.theta, model.beta, model.sigma2, model.loglik, len(y), len(W),
                    fl, model.converged, 0)


def forecast(model: ARIMAFit, y, h: int, X=None, Xf=None, mean: bool = True, levels=(0.80, 0.95)) -> dict:
    """h-step forecasts of y with central intervals.

    The ARMA part comes from the filter's final state (exact given the data). Undifferencing uses y's history,
    and the variance uses the ψ-weights of θ*(B) / (φ*(B) δ(B)), which is exact once the filter has converged.
    `model` must have been fitted or refiltered on exactly this y (and X).
    """
    order = model.order
    y, Xm = _design(y, X, order, mean)
    if Xm.shape[1]:
        Xf_cols = [] if Xf is None else [np.asarray(Xf, float).reshape(h, -1)]
        if mean and order.d == 0 and order.D == 0:
            Xf_cols.insert(0, np.ones((h, 1)))
        Xfm = np.hstack(Xf_cols)
        xb_hist, xb_fut = Xm @ model.beta, Xfm @ model.beta
    else:
        xb_hist, xb_fut = np.zeros(len(y)), np.zeros(h)
    T, R = system(model.phi, model.theta)
    a = model.filt.a[:, 0] - (model.filt.a[:, 1:] @ model.beta if len(model.beta) else 0.0)
    w = np.empty(h)
    for i in range(h):
        w[i] = a[0]
        a = T @ a
    # w is the forecast of δ(B)(y − xβ); undo the differencing on u = y − xβ
    u = list(y - xb_hist)
    delta = diff_poly(order)
    for i in range(h):
        u.append(w[i] + sum(delta[j] * u[-1 - j] for j in range(len(delta))))
    mean_f = np.array(u[len(y) :]) + xb_fut
    full_ar = np.convolve(np.r_[1.0, -model.phi], np.r_[1.0, -delta])[1:] * -1
    psi = AR.psi_weights(full_ar, model.theta, h)
    sd = np.sqrt(model.sigma2 * np.cumsum(psi**2))
    out = {"mean": mean_f, "sd": sd, "lo": {}, "hi": {}}
    for lv in levels:
        out["lo"][lv], out["hi"][lv] = mean_f - Z[lv] * sd, mean_f + Z[lv] * sd
    return out
