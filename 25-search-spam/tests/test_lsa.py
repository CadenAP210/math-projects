import numpy as np
import pytest

from sift import data
from sift import index as I
from sift import lsa as L


@pytest.fixture(scope="module")
def cran():
    c = data.cranfield()
    return c, I.build(data.documents(c), c["ids"])


def test_term_doc_columns_are_unit_ltc_vectors(cran):
    _, idx = cran
    A = L.term_doc_matrix(idx)
    norms = np.sqrt(np.bincount(A.col, A.val**2, minlength=A.shape[1]))
    assert np.allclose(norms[idx.length > 0], 1.0)


def test_lanczos_svd_matches_dense_svd(cran):
    _, idx = cran
    A = L.term_doc_matrix(idx)
    U, s, Vt, resid, steps = L.gkl_svd(A, 60)
    ref = np.linalg.svd(A.dense(), compute_uv=False)[:60]
    assert np.abs(s - ref).max() < 1e-10 * ref[0]
    assert resid.max() < 1e-8
    assert np.abs(U.T @ U - np.eye(60)).max() < 1e-10
    assert np.abs(Vt @ Vt.T - np.eye(60)).max() < 1e-10
    D = A.dense()
    assert np.allclose(D @ Vt.T, U * s, atol=1e-10)


def test_lsa_cosine_in_subspace(cran):
    c, idx = cran
    lsa = L.fit(idx, 50)
    q = c["queries"]["1"]
    s = lsa.scores(q)
    assert s.shape == (1400,) and np.all(np.abs(s) <= 1 + 1e-12)
    # projecting the query's ltc vector onto span(U) by hand gives the same cosines
    qv = lsa.query_vec(q)
    D = lsa.doc_vec_k(50)
    assert np.allclose(s, D @ qv / np.linalg.norm(qv))


def test_neighbours_find_related_words(cran):
    _, idx = cran
    lsa = L.fit(idx, 150)
    near = [t for t, _ in lsa.neighbours("boundari", 5)]
    assert "layer" in near
    near = [t for t, _ in lsa.neighbours("heat", 5)]
    assert "transfer" in near


def test_fuse_endpoints():
    b = np.array([4.0, 2.0, 0.0])
    l = np.array([0.1, 0.9, 0.5])
    assert np.allclose(L.fuse(b, l, 0.0), [1, 0.5, 0])
    assert np.allclose(L.fuse(b, l, 1.0), l)
