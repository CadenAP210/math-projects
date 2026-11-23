"""P1 finite elements for −Δu = f with Dirichlet conditions.

Weak form: find u with u = g on the boundary such that ∫ ∇u·∇v = ∫ f v for every v vanishing there.
With hat functions φᵢ this becomes K U = F, where Kᵢⱼ = ∫ ∇φᵢ·∇φⱼ and Fᵢ = ∫ f φᵢ.

On one triangle the hats are its barycentric coordinates λ₀, λ₁, λ₂. They are linear, so their gradients
are constant, and the local stiffness matrix is area · GᵀG where the columns of G are ∇λ₀, ∇λ₁, ∇λ₂.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .mesh import Mesh, edges
from .sparse import CSR, cg

# Dunavant's 7-point rule on the reference triangle, exact for polynomials of degree 5.
# Rows are barycentric coordinates; weights sum to 1 (multiply by the area).
_a1, _b1 = 0.059715871789770, 0.470142064105115
_a2, _b2 = 0.797426985353087, 0.101286507323456
QUAD_BARY = np.array([
    [1 / 3, 1 / 3, 1 / 3],
    [_a1, _b1, _b1], [_b1, _a1, _b1], [_b1, _b1, _a1],
    [_a2, _b2, _b2], [_b2, _a2, _b2], [_b2, _b2, _a2],
])
QUAD_W = np.array([0.225, *[0.132394152788506] * 3, *[0.125939180544827] * 3])


def gradients(mesh: Mesh):
    """Gradients of the barycentric coordinates, (m, 3, 2), and the element areas (m,).

    For vertices (x₀, y₀), (x₁, y₁), (x₂, y₂) and twice-area D, ∇λ₀ = (y₁ − y₂, x₂ − x₁) / D and the
    others follow by cycling the indices. Each is perpendicular to the opposite edge and points into the
    triangle, with length 1 / height."""
    P = mesh.nodes[mesh.elems]  # (m, 3, 2)
    x, y = P[..., 0], P[..., 1]
    D = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    gx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / D[:, None]
    gy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / D[:, None]
    return np.stack([gx, gy], 2), D / 2


def local_stiffness(tri) -> np.ndarray:
    """The 3×3 stiffness matrix of a single triangle given as three (x, y) vertices."""
    m = Mesh(np.asarray(tri, float), np.array([[0, 1, 2]]), np.zeros((0, 2), int), np.zeros(0, int))
    G, A = gradients(m)
    return np.abs(A[0]) * G[0] @ G[0].T


def quad_points(mesh: Mesh) -> np.ndarray:
    """Physical quadrature points, (m, 7, 2)."""
    return np.einsum("qk,mkd->mqd", QUAD_BARY, mesh.nodes[mesh.elems])


def assemble(mesh: Mesh, f: Callable | float | None = None):
    """Global stiffness matrix K and load vector F."""
    G, A = gradients(mesh)
    Kloc = A[:, None, None] * np.einsum("mid,mjd->mij", G, G)
    t = mesh.elems
    rows = np.repeat(t, 3, axis=1)
    cols = np.tile(t, (1, 3))
    K = CSR.from_triplets(rows, cols, Kloc.reshape(len(t), 9), (mesh.n_nodes, mesh.n_nodes))
    F = np.zeros(mesh.n_nodes)
    if f is not None:
        if callable(f):
            X = quad_points(mesh)
            fq = f(X[..., 0], X[..., 1])  # (m, 7)
        else:
            fq = np.full((len(t), len(QUAD_W)), float(f))
        Floc = A[:, None] * np.einsum("q,mq,qk->mk", QUAD_W, fq, QUAD_BARY)
        F = np.bincount(t.ravel(), Floc.ravel(), mesh.n_nodes)
    return K, F


@dataclass
class Solution:
    mesh: Mesh
    u: np.ndarray
    iterations: int
    residuals: list[float]
    free: np.ndarray


def solve(mesh: Mesh, f=None, g: Callable | float = 0.0, dirichlet_tags=None, tol: float = 1e-10,
          K=None, F=None) -> Solution:
    """Solve −Δu = f with u = g on the Dirichlet boundary (all of it by default; elsewhere ∂u/∂n = 0).

    The Dirichlet values are moved to the right-hand side: K_ff U_f = F_f − K_fd g_d. K_ff is symmetric
    positive definite as long as some boundary is Dirichlet, so conjugate gradients applies."""
    if K is None:
        K, F = assemble(mesh, f)
    fixed = np.zeros(mesh.n_nodes, bool)
    fixed[mesh.boundary_nodes(dirichlet_tags)] = True
    u = np.zeros(mesh.n_nodes)
    X = mesh.nodes[fixed]
    u[fixed] = g(X[:, 0], X[:, 1]) if callable(g) else g
    free = ~fixed
    rhs = F - K @ u
    Kff = K.submatrix(free, free)
    res = cg(Kff, rhs[free], tol=tol)
    u[free] = res.x
    return Solution(mesh, u, res.iterations, res.residuals, free)


def errors(mesh: Mesh, u: np.ndarray, exact: Callable, grad: Callable):
    """L² error ‖u − uₕ‖ and H¹-seminorm error ‖∇(u − uₕ)‖, by the 7-point rule on every triangle."""
    G, A = gradients(mesh)
    X = quad_points(mesh)
    uq = np.einsum("qk,mk->mq", QUAD_BARY, u[mesh.elems])
    e0 = (exact(X[..., 0], X[..., 1]) - uq) ** 2
    gh = np.einsum("mk,mkd->md", u[mesh.elems], G)  # constant per element
    gx, gy = grad(X[..., 0], X[..., 1])
    e1 = (gx - gh[:, None, 0]) ** 2 + (gy - gh[:, None, 1]) ** 2
    l2 = np.sqrt(np.sum(A[:, None] * QUAD_W * e0))
    h1 = np.sqrt(np.sum(A[:, None] * QUAD_W * e1))
    return float(l2), float(h1)


def estimate(mesh: Mesh, u: np.ndarray, f=None) -> np.ndarray:
    """Residual a-posteriori error indicator ηₜ for each element.

    ηₜ² = hₜ² ‖f‖²ₜ + ½ Σ over interior edges E of T of h_E ‖[∂uₕ/∂n]‖²_E.
    For P1, Δuₕ = 0 inside each triangle, so the element residual is just f; the jump of the normal
    derivative across an edge is constant along it. The ½ shares each edge between its two triangles."""
    G, A = gradients(mesh)
    gh = np.einsum("mk,mkd->md", u[mesh.elems], G)
    E, ee = edges(mesh.elems)
    m = mesh.n_elems
    # Elements on each side of each edge.
    owner = np.full((len(E), 2), -1)
    flat = ee.ravel()
    elem = np.repeat(np.arange(m), 3)
    order = np.argsort(flat, kind="stable")
    fs, es = flat[order], elem[order]
    starts = np.r_[True, fs[1:] != fs[:-1]]
    owner[fs[starts], 0] = es[starts]
    second = ~starts
    owner[fs[second], 1] = es[second]
    inner = owner[:, 1] >= 0
    d = mesh.nodes[E[:, 1]] - mesh.nodes[E[:, 0]]
    hE = np.linalg.norm(d, axis=1)
    n = np.column_stack([d[:, 1], -d[:, 0]]) / hE[:, None]
    jump = np.zeros(len(E))
    L, R = owner[inner, 0], owner[inner, 1]
    jump[inner] = ((gh[L] - gh[R]) * n[inner]).sum(1)
    edge_term = hE * hE * jump**2  # h_E · ‖jump‖² with ‖·‖² = jump² · |E|
    eta2 = 0.5 * np.bincount(elem, edge_term[flat], m)
    if f is not None:
        hT = mesh.diameters()
        if callable(f):
            X = quad_points(mesh)
            f2 = np.sum(A[:, None] * QUAD_W * f(X[..., 0], X[..., 1]) ** 2, 1)
        else:
            f2 = A * float(f) ** 2
        eta2 += hT**2 * f2
    return np.sqrt(eta2)


def interpolate(mesh: Mesh, fn: Callable) -> np.ndarray:
    return fn(mesh.nodes[:, 0], mesh.nodes[:, 1])
