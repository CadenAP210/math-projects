"""Plane-stress linear elasticity with vector P1 elements.

Find the displacement u = (u₁, u₂) such that, for every admissible virtual displacement v,

    ∫ σ(u) : ε(v) t dA = ∫ b · v t dA + ∫ g · v t ds,

where ε(u) = ½(∇u + ∇uᵀ) is the strain, σ = D ε the stress (Hooke's law), t the plate thickness, b a body
force and g a traction on the loaded boundary. This is the same integration by parts as for Poisson, with
the stress taking the place of the gradient.

Unknowns are interleaved: [u₁ at node 0, u₂ at node 0, u₁ at node 1, …]. Strains are written in Voigt form
(ε₁₁, ε₂₂, γ₁₂) with γ₁₂ = 2ε₁₂; on each triangle ε = B uₑ with a constant 3 × 6 matrix B built from the same
barycentric gradients as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .mesh import Mesh
from .poisson import QUAD_BARY, QUAD_W, gradients, quad_points
from .sparse import CSR, cg


@dataclass(frozen=True)
class Material:
    E: float  # Young's modulus
    nu: float  # Poisson's ratio
    thickness: float = 1.0

    def D(self) -> np.ndarray:
        """Plane stress: σ₃₃ = 0, the right model for a thin plate loaded in its own plane."""
        E, v = self.E, self.nu
        return E / (1 - v * v) * np.array([[1, v, 0], [v, 1, 0], [0, 0, (1 - v) / 2]])


POLYCARBONATE = Material(E=2400.0, nu=0.38, thickness=6.0)  # MPa and mm: the usual photoelastic model plastic
FRINGE_CONSTANT = 7.0  # N/mm per fringe for polycarbonate in white light (about 570 nm)


def strain_matrices(mesh: Mesh):
    """B for every element, (m, 3, 6), and the areas."""
    G, A = gradients(mesh)
    m = mesh.n_elems
    B = np.zeros((m, 3, 6))
    B[:, 0, 0::2] = G[:, :, 0]
    B[:, 1, 1::2] = G[:, :, 1]
    B[:, 2, 0::2] = G[:, :, 1]
    B[:, 2, 1::2] = G[:, :, 0]
    return B, A


def dofs(mesh: Mesh) -> np.ndarray:
    """Global unknown numbers of each element's six local unknowns, (m, 6)."""
    t = mesh.elems
    return np.stack([2 * t[:, 0], 2 * t[:, 0] + 1, 2 * t[:, 1], 2 * t[:, 1] + 1, 2 * t[:, 2], 2 * t[:, 2] + 1], 1)


def assemble(mesh: Mesh, mat: Material, body: Callable | None = None):
    B, A = strain_matrices(mesh)
    D = mat.D()
    Kloc = mat.thickness * A[:, None, None] * np.einsum("mki,kl,mlj->mij", B, D, B)
    d = dofs(mesh)
    n = 2 * mesh.n_nodes
    K = CSR.from_triplets(np.repeat(d, 6, 1), np.tile(d, (1, 6)), Kloc.reshape(len(d), 36), (n, n))
    F = np.zeros(n)
    if body is not None:
        X = quad_points(mesh)
        bx, by = body(X[..., 0], X[..., 1])
        for comp, bq in ((0, bx), (1, by)):
            loc = mat.thickness * A[:, None] * np.einsum("q,mq,qk->mk", QUAD_W, bq, QUAD_BARY)
            F += np.bincount((2 * mesh.elems + comp).ravel(), loc.ravel(), n)
    return K, F


def traction(mesh: Mesh, tags, g, thickness: float = 1.0) -> np.ndarray:
    """Load vector of a constant traction g = (g₁, g₂) (force per area) on the boundary edges with `tags`.
    A constant on a straight edge integrates against each end's hat function to half the edge's share."""
    F = np.zeros(2 * mesh.n_nodes)
    e = mesh.bnd_edges[np.isin(mesh.bnd_tags, list(tags))]
    L = np.linalg.norm(mesh.nodes[e[:, 1]] - mesh.nodes[e[:, 0]], axis=1)
    for comp in range(2):
        F += np.bincount((2 * e + comp).ravel(), np.repeat(0.5 * L * g[comp] * thickness, 2), 2 * mesh.n_nodes)
    return F


@dataclass
class ElasticSolution:
    mesh: Mesh
    u: np.ndarray  # (n, 2)
    stress: np.ndarray  # (m, 3): σ₁₁, σ₂₂, σ₁₂, constant on each element
    iterations: int


def solve(mesh: Mesh, mat: Material, F: np.ndarray, fixed_tags, K=None, tol: float = 1e-9,
          fixed_value: Callable | None = None, x0=None) -> ElasticSolution:
    """Solve K U = F with both components fixed on the edges with `fixed_tags` (to zero, or fixed_value)."""
    if K is None:
        K, _ = assemble(mesh, mat)
    nodes = mesh.boundary_nodes(fixed_tags)
    fixed = np.zeros(2 * mesh.n_nodes, bool)
    fixed[2 * nodes] = fixed[2 * nodes + 1] = True
    U = np.zeros(2 * mesh.n_nodes)
    if fixed_value is not None:
        vx, vy = fixed_value(mesh.nodes[nodes, 0], mesh.nodes[nodes, 1])
        U[2 * nodes], U[2 * nodes + 1] = vx, vy
    free = ~fixed
    rhs = (F - K @ U)[free]
    res = cg(K.submatrix(free, free), rhs, x0=None if x0 is None else x0[free], tol=tol)
    U[free] = res.x
    return ElasticSolution(mesh, U.reshape(-1, 2), stresses(mesh, mat, U), res.iterations)


def stresses(mesh: Mesh, mat: Material, U: np.ndarray) -> np.ndarray:
    B, _ = strain_matrices(mesh)
    eps = np.einsum("mij,mj->mi", B, np.asarray(U).ravel()[dofs(mesh)])
    return eps @ mat.D().T


def nodal(mesh: Mesh, per_elem: np.ndarray) -> np.ndarray:
    """Area-weighted average of element values at the nodes: a simple stress recovery for drawing."""
    A = mesh.areas()
    w = np.bincount(mesh.elems.ravel(), np.repeat(A, 3), mesh.n_nodes)
    vals = np.atleast_2d(per_elem.T).T
    out = np.column_stack([np.bincount(mesh.elems.ravel(), np.repeat(A * vals[:, k], 3), mesh.n_nodes)
                           for k in range(vals.shape[1])]) / w[:, None]
    return out if per_elem.ndim > 1 else out[:, 0]


def von_mises(s: np.ndarray) -> np.ndarray:
    sx, sy, txy = s[..., 0], s[..., 1], s[..., 2]
    return np.sqrt(sx * sx - sx * sy + sy * sy + 3 * txy * txy)


def principal_difference(s: np.ndarray) -> np.ndarray:
    """σ₁ − σ₂, which is what a polariscope sees: fringe order N = t (σ₁ − σ₂) / f_σ."""
    return 2 * np.hypot((s[..., 0] - s[..., 1]) / 2, s[..., 2])


def principal_angle(s: np.ndarray) -> np.ndarray:
    return 0.5 * np.arctan2(2 * s[..., 2], s[..., 0] - s[..., 1])


def strain_energy(mesh: Mesh, mat: Material, U: np.ndarray) -> float:
    B, A = strain_matrices(mesh)
    eps = np.einsum("mij,mj->mi", B, np.asarray(U).ravel()[dofs(mesh)])
    return float(0.5 * mat.thickness * np.sum(A * np.einsum("mi,ij,mj->m", eps, mat.D(), eps)))


def errors(mesh: Mesh, U: np.ndarray, exact: Callable, grad: Callable):
    """L² error of the displacement and H¹-seminorm error (all four displacement-gradient components)."""
    G, A = gradients(mesh)
    X = quad_points(mesh)
    U = np.asarray(U).reshape(-1, 2)
    ux, uy = exact(X[..., 0], X[..., 1])
    uq = np.einsum("qk,mkc->mqc", QUAD_BARY, U[mesh.elems])
    e0 = (ux - uq[..., 0]) ** 2 + (uy - uq[..., 1]) ** 2
    gh = np.einsum("mkc,mkd->mcd", U[mesh.elems], G)  # (m, 2 components, 2 directions)
    g = grad(X[..., 0], X[..., 1])  # ((dux/dx, dux/dy), (duy/dx, duy/dy)), each (m, 7)
    e1 = sum((g[c][d] - gh[:, None, c, d]) ** 2 for c in range(2) for d in range(2))
    return float(np.sqrt(np.sum(A[:, None] * QUAD_W * e0))), float(np.sqrt(np.sum(A[:, None] * QUAD_W * e1)))


def zz_estimate(mesh: Mesh, stress: np.ndarray) -> np.ndarray:
    """Zienkiewicz–Zhu indicator: how far the piecewise-constant stress is from its smoothed, continuous
    version, ηₜ² = ∫ₜ |σ* − σₕ|². Large where the stress changes fast: fillets, holes, corners."""
    star = nodal(mesh, stress)[mesh.elems]  # (m, 3 vertices, 3 components)
    sq = np.einsum("qk,mkc->mqc", QUAD_BARY, star)
    diff = ((sq - stress[:, None, :]) ** 2).sum(2)
    return np.sqrt(mesh.areas() * (QUAD_W * diff).sum(1))
