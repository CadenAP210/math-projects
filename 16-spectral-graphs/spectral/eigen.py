"""Eigenvalues of large sparse matrices from matrix-vector products only.

Lanczos (symmetric). Starting from a unit vector q₁, the three-term recurrence
    β_{j} q_{j+1} = M q_j − α_j q_j − β_{j−1} q_{j−1},     α_j = q_jᵀ M q_j
builds an orthonormal basis Q_k of the Krylov space span{q₁, M q₁, …, M^{k−1} q₁} in which M is tridiagonal,
Q_kᵀ M Q_k = T_k. The eigenvalues of T_k (Ritz values) approach M's extreme eigenvalues first, and an eigenpair
(θ, s) of T_k gives a Ritz vector Q_k s whose residual is exactly |β_k s_k|. In floating point the qⱼ lose
orthogonality as soon as a Ritz value converges, and copies of converged eigenvalues appear ("ghosts"); full
reorthogonalization against all previous vectors prevents that, at O(nk) extra cost per step.

Arnoldi is the same idea for a nonsymmetric matrix: the projected matrix is upper Hessenberg instead of
tridiagonal. It is used here to find λ₂ of a Google matrix too large to diagonalize densely.

Inverse (subspace) iteration solves L Y = X for a block X and orthonormalizes, which amplifies the components
along the smallest eigenvalues by 1/λ. Each solve uses conjugate gradients, which needs L to be symmetric positive
definite: the Laplacian has the constant vector in its null space, so the iteration works in the subspace
orthogonal to it (or to D^(1/2)1 for the normalized Laplacian).
"""

from __future__ import annotations

import numpy as np


def lanczos(matvec, n: int, k: int = 6, which: str = "smallest", max_steps: int | None = None, tol: float = 1e-10,
            rng=None, v0=None, deflate=None, record: bool = False):
    """The k smallest (or largest) eigenpairs of a symmetric operator. Checks convergence every few steps by the
    residual bound |β s_last| ≤ tol·‖M‖ for each wanted pair.

    deflate: an n × j orthonormal block (or a vector) to project out of every Krylov vector, such as a known null
    vector. record: also return the Ritz values after every step, for convergence plots.
    Returns (values, vectors, info)."""
    rng = np.random.default_rng(0) if rng is None else rng
    max_steps = min(n, max_steps or max(4 * k + 40, 120))
    z = None if deflate is None else np.asarray(deflate, float).reshape(n, -1)
    project = (lambda x: x) if z is None else (lambda x: x - z @ (z.T @ x))
    q = project(rng.standard_normal(n) if v0 is None else np.asarray(v0, float))
    q /= np.linalg.norm(q)
    Q = np.zeros((n, max_steps + 1))
    Q[:, 0] = q
    alpha = np.zeros(max_steps)
    beta = np.zeros(max_steps)
    history = []
    scale = 0.0
    steps = 0
    vals = vecs = None
    for j in range(max_steps):
        w = project(matvec(Q[:, j]))
        alpha[j] = Q[:, j] @ w
        w -= alpha[j] * Q[:, j]
        if j:
            w -= beta[j - 1] * Q[:, j - 1]
        # Full reorthogonalization, twice ("twice is enough", Kahan–Parlett).
        for _ in range(2):
            w -= Q[:, :j + 1] @ (Q[:, :j + 1].T @ w)
        beta[j] = np.linalg.norm(w)
        steps = j + 1
        if record or steps >= k and (steps % 5 == 0 or beta[j] < 1e-12 or steps == max_steps):
            t = np.diag(alpha[:steps]) + np.diag(beta[:steps - 1], 1) + np.diag(beta[:steps - 1], -1)
            theta, s = np.linalg.eigh(t)
            if record:
                history.append(theta.copy())
            if steps >= k:
                scale = max(scale, np.abs(theta).max())
                pick = np.arange(k) if which == "smallest" else np.arange(steps - k, steps)[::-1]
                resid = np.abs(beta[j] * s[-1, pick])
                vals, vecs = theta[pick], s[:, pick]
                if np.all(resid <= tol * max(scale, 1e-300)) or beta[j] < 1e-12:
                    break
        if beta[j] < 1e-12:
            break
        Q[:, j + 1] = w / beta[j]
    x = Q[:, :steps] @ vecs
    x /= np.linalg.norm(x, axis=0)
    info = {"steps": steps, "matvecs": steps}
    if record:
        info["history"] = history
    return vals, x, info


def arnoldi(matvec, n: int, steps: int = 80, rng=None, v0=None):
    """Ritz values of a nonsymmetric operator after `steps` Arnoldi steps (with reorthogonalization), sorted by
    decreasing magnitude."""
    rng = np.random.default_rng(0) if rng is None else rng
    Q = np.zeros((n, steps + 1))
    H = np.zeros((steps + 1, steps))
    q = rng.standard_normal(n) if v0 is None else np.asarray(v0, float)
    Q[:, 0] = q / np.linalg.norm(q)
    m = steps
    for j in range(steps):
        w = matvec(Q[:, j])
        for _ in range(2):
            h = Q[:, :j + 1].T @ w
            w -= Q[:, :j + 1] @ h
            H[:j + 1, j] += h
        H[j + 1, j] = np.linalg.norm(w)
        if H[j + 1, j] < 1e-12:
            m = j + 1
            break
        Q[:, j + 1] = w / H[j + 1, j]
    ev = np.linalg.eigvals(H[:m, :m])
    return ev[np.argsort(-np.abs(ev))]


def conjugate_gradient(matvec, b: np.ndarray, tol: float = 1e-10, max_iter: int = 1000, project=None):
    """Solve M x = b for symmetric positive definite M (on the subspace kept by `project`). Works on a block of
    right-hand sides column by column. Returns (x, iterations of the slowest column)."""
    project = project or (lambda v: v)
    if b.ndim == 2:
        cols = [conjugate_gradient(matvec, b[:, j], tol, max_iter, project) for j in range(b.shape[1])]
        return np.stack([c[0] for c in cols], 1), max(c[1] for c in cols)
    b = project(b)
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = r @ r
    target = tol * tol * max(rr, 1e-300)
    it = 0
    for it in range(1, max_iter + 1):
        mp = project(matvec(p))
        a = rr / (p @ mp)
        x += a * p
        r -= a * mp
        new = r @ r
        if new <= target:
            break
        p = r + (new / rr) * p
        rr = new
    return x, it


def inverse_iteration(matvec, n: int, k: int, null, tol: float = 1e-8, max_iter: int = 300, cg_tol: float = 1e-10,
                      guard: int = 4, rng=None, record: bool = False):
    """The k smallest eigenpairs of a positive semidefinite operator above its known null vector `null`, by block
    inverse iteration with Rayleigh–Ritz. Each sweep solves M Y = X with CG on the complement of `null`. The block
    carries `guard` extra vectors, so the i-th wanted pair converges like (λᵢ / λ_{k+guard+1})ˢʷᵉᵉᵖ rather than
    (λᵢ / λᵢ₊₁)ˢʷᵉᵉᵖ, which matters when the small eigenvalues are close together.
    Returns (values, vectors, info) with info['sweeps'], info['cg'] (total CG steps) and info['matvecs']."""
    rng = np.random.default_rng(0) if rng is None else rng
    z = np.asarray(null, float)
    z = z / np.linalg.norm(z)
    project = lambda v: v - np.outer(z, z @ v) if v.ndim == 2 else v - z * (z @ v)
    b = min(k + guard, n - 1)
    x, _ = np.linalg.qr(project(rng.standard_normal((n, b))))
    total_cg = 0
    history = []
    vals = None
    for sweep in range(1, max_iter + 1):
        y, its = conjugate_gradient(matvec, x, cg_tol, project=project)
        total_cg += its * b
        x, _ = np.linalg.qr(project(y))
        mx = matvec(x)
        h = x.T @ mx
        vals, s = np.linalg.eigh((h + h.T) / 2)
        x = x @ s
        mx = mx @ s
        resid = np.linalg.norm(mx - x * vals, axis=0)[:k]
        if record:
            history.append(resid.max())
        if resid.max() < tol * max(abs(vals[:k]).max(), 1e-300):
            break
    info = {"sweeps": sweep, "cg": total_cg, "matvecs": total_cg + sweep * b}
    if record:
        info["history"] = history
    return vals[:k], x[:, :k], info


def power_iteration(matvec, n: int, tol: float = 1e-12, max_iter: int = 10000, rng=None):
    """Dominant eigenpair by repeated multiplication, with the eigenvalue from the Rayleigh quotient."""
    rng = np.random.default_rng(0) if rng is None else rng
    x = rng.random(n)
    x /= np.linalg.norm(x)
    lam = 0.0
    for it in range(1, max_iter + 1):
        y = matvec(x)
        new = x @ y
        x = y / np.linalg.norm(y)
        if abs(new - lam) <= tol * abs(new):
            lam = new
            break
        lam = new
    return lam, x, it
