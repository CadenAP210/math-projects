import numpy as np
import pytest

from spectral import eigen as E
from spectral import graph as G


def test_lanczos_matches_dense_both_ends():
    rng = np.random.default_rng(0)
    g = G.erdos_renyi(80, 0.1, rng)
    ev = np.linalg.eigvalsh(g.laplacian_dense())
    lo, _, _ = E.lanczos(g.laplacian, g.n, k=4)
    hi, _, _ = E.lanczos(g.laplacian, g.n, k=3, which="largest")
    assert np.allclose(lo, ev[:4], atol=1e-9) and np.allclose(hi, ev[::-1][:3], atol=1e-9)


def test_lanczos_vectors_are_eigenvectors():
    g, _ = G.load("email")
    vals, vecs, info = E.lanczos(g.normalized_laplacian, g.n, k=5)
    res = g.normalized_laplacian(vecs) - vecs * vals
    assert np.abs(res).max() < 1e-7 and info["steps"] < 150
    assert np.allclose(vecs.T @ vecs, np.eye(5), atol=1e-8)


def test_against_eigsh():
    sp = pytest.importorskip("scipy.sparse")
    sla = pytest.importorskip("scipy.sparse.linalg")
    g, _ = G.load("polblogs")
    a = sp.csr_matrix((g.data, (g.rows, g.indices)), shape=(g.n, g.n))
    s = sp.diags(1 / np.sqrt(g.degree))
    ref = np.sort(sla.eigsh(sp.eye(g.n) - s @ a @ s, k=6, sigma=-1e-3)[0])
    vals, _, _ = E.lanczos(g.normalized_laplacian, g.n, k=6)
    inv, _, _ = E.inverse_iteration(g.normalized_laplacian, g.n, 5, np.sqrt(g.degree))
    assert np.allclose(vals, ref, atol=1e-10) and np.allclose(inv, ref[1:], atol=1e-10)


def test_conjugate_gradient_and_power_iteration():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((40, 40))
    spd = m @ m.T + 40 * np.eye(40)
    b = rng.standard_normal(40)
    x, _ = E.conjugate_gradient(lambda v: spd @ v, b, tol=1e-12)
    assert np.allclose(spd @ x, b)
    lam, _, _ = E.power_iteration(lambda v: spd @ v, 40, tol=1e-14)
    assert np.isclose(lam, np.linalg.eigvalsh(spd).max(), rtol=1e-6)


def test_arnoldi_nonsymmetric():
    rng = np.random.default_rng(2)
    m = rng.standard_normal((60, 60))
    ev = np.linalg.eigvals(m)
    ritz = E.arnoldi(lambda v: m @ v, 60, steps=60)
    assert np.isclose(np.abs(ritz[0]), np.abs(ev).max())
