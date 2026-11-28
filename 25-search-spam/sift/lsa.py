"""Latent semantic analysis: a truncated SVD of the term-document matrix.

A (terms × documents) holds each document's ltc TF-IDF vector as a column. Its best rank-k approximation
A_k = U_k Σ_k V_kᵀ (Eckart–Young) keeps the k directions along which documents vary most. Words that occur in
the same documents ("aircraft", "airplane", "aeroplane") load on the same directions, so a query and a document
can be close in that k-dimensional space even when they share no word at all.

The SVD comes from Golub–Kahan–Lanczos bidiagonalization. Starting from a unit vector p₁ in document space it
builds orthonormal bases P (documents) and Q (terms) and a lower-bidiagonal B with A P = Q B, using only the
products A x and Aᵀ y. The singular values of the small matrix B converge to A's largest ones first. Lanczos
vectors lose orthogonality in floating point, so each new vector is re-orthogonalised against all previous
ones (twice, "twice is enough").

Retrieval: query q (an ltc vector) and document d are compared by the cosine of U_kᵀ q and U_kᵀ d = Σ_k V_kᵀ e_d,
both projected onto the same k-dimensional subspace of term space.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .index import Index
from .sparse import Coo
from .text import terms as tokenize


def term_doc_matrix(idx: Index) -> Coo:
    """The (V × N) matrix of unit-length ltc document vectors."""
    term = np.repeat(np.arange(len(idx.df)), np.diff(idx.ptr))
    w = (1.0 + np.log(idx.tf)) * idx.idf("ltc")[term]
    w = w / idx.norm_ltc[idx.doc]
    return Coo(term, idx.doc, w, (len(idx.df), idx.n_docs))


def _reorth(x: np.ndarray, basis: np.ndarray) -> np.ndarray:
    for _ in range(2):
        x = x - basis @ (basis.T @ x)
    return x


def gkl_svd(A: Coo, k: int, tol: float = 1e-10, chunk: int = 50, max_steps: int | None = None, seed: int = 0):
    """Top-k singular triplets of A by Golub–Kahan–Lanczos with full reorthogonalisation.

    After j steps, A P_j = Q_j B_j exactly and Aᵀ Q_j = P_j B_jᵀ + β_j p_{j+1} e_jᵀ. So for a singular triplet
    (σ, ũ, ṽ) of B_j the vectors u = Q_j ũ, v = P_j ṽ satisfy A v = σ u exactly, and ‖Aᵀ u − σ v‖ = β_j |e_jᵀ ũ|.
    That bound costs nothing to evaluate, and the iteration runs until it is below tol · σ_1 for all k triplets.
    TF-IDF matrices have flat spectra, so this typically takes three to four times k steps.

    Returns U (m × k), s (k,), Vt (k × n), the measured residuals ‖Aᵀ u_i − s_i v_i‖ and the number of steps."""
    m, n = A.shape
    cap = min(max_steps or min(m, n), min(m, n))
    rng = np.random.default_rng(seed)
    P = np.zeros((n, cap + 1))
    Q = np.zeros((m, cap))
    alpha = np.zeros(cap)
    beta = np.zeros(cap)
    p = rng.standard_normal(n)
    P[:, 0] = p / np.linalg.norm(p)
    j = 0
    while j < cap:
        stop = min(j + max(chunk, k + 10 if j == 0 else chunk), cap)
        while j < stop:
            q = A.matvec(P[:, j]) - (beta[j - 1] * Q[:, j - 1] if j else 0.0)
            q = _reorth(q, Q[:, :j])
            alpha[j] = np.linalg.norm(q)
            Q[:, j] = q / alpha[j]
            p = A.rmatvec(Q[:, j]) - alpha[j] * P[:, j]
            p = _reorth(p, P[:, : j + 1])
            beta[j] = np.linalg.norm(p)
            j += 1
            if beta[j - 1] < 1e-14:
                break
            P[:, j] = p / beta[j - 1]
        B = np.diag(alpha[:j]) + np.diag(beta[: j - 1], 1)
        Ub, s, Vbt = np.linalg.svd(B)
        kk = min(k, j)
        bound = beta[j - 1] * np.abs(Ub[j - 1, :kk])
        if (j >= k and bound.max() < tol * s[0]) or beta[j - 1] < 1e-14:
            break
    k = min(k, j)
    U = Q[:, :j] @ Ub[:, :k]
    Vt = (P[:, :j] @ Vbt[:k].T).T
    resid = np.array([np.linalg.norm(A.rmatvec(U[:, i]) - s[i] * Vt[i]) for i in range(k)])
    return U, s[:k], Vt, resid, j


@dataclass
class Lsa:
    U: np.ndarray        # (V, k) term directions
    s: np.ndarray        # (k,)
    Vt: np.ndarray       # (k, N)
    doc_vec: np.ndarray  # (N, k) unit-length Σ V^T columns
    idx: Index

    def query_vec(self, query: str, analyzer=tokenize) -> np.ndarray:
        idf = self.idx.idf("ltc")
        q = np.zeros(self.U.shape[1])
        for t, c in Counter(analyzer(query)).items():
            j = self.idx.vocab.get(t)
            if j is not None:
                q += (1.0 + np.log(c)) * idf[j] * self.U[j]
        nq = np.linalg.norm(q)
        return q / nq if nq > 0 else q

    def scores(self, query: str, k: int | None = None) -> np.ndarray:
        """Cosine in the first k dimensions (all of them by default)."""
        k = k or len(self.s)
        q = self.query_vec(query)[:k]
        D = self.doc_vec_k(k)
        nq = np.linalg.norm(q)
        return D @ (q / nq) if nq > 0 else np.zeros(D.shape[0])

    def doc_vec_k(self, k: int) -> np.ndarray:
        D = (self.Vt[:k] * self.s[:k, None]).T
        return D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-300)

    def neighbours(self, term: str, n: int = 8, k: int | None = None, min_df: int = 3) -> list[tuple[str, float]]:
        """Terms whose vectors U_k Σ_k point the same way as this one's."""
        k = k or len(self.s)
        j = self.idx.vocab.get(term)
        if j is None:
            return []
        T = self.U[:, :k] * self.s[:k]
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
        sim = T @ T[j]
        sim[self.idx.df < min_df] = -np.inf
        sim[j] = -np.inf
        inv = {v: t for t, v in self.idx.vocab.items()}
        best = np.argsort(-sim)[:n]
        return [(inv[i], float(sim[i])) for i in best]


def fit(idx: Index, k: int = 200, seed: int = 0) -> Lsa:
    A = term_doc_matrix(idx)
    U, s, Vt, _, _ = gkl_svd(A, k, seed=seed)
    lsa = Lsa(U, s, Vt, np.zeros(0), idx)
    lsa.doc_vec = lsa.doc_vec_k(k)
    return lsa


def fuse(bm25: np.ndarray, lsa: np.ndarray, weight: float) -> np.ndarray:
    """Blend BM25 (scaled so the query's best document scores 1) with the LSA cosine."""
    top = bm25.max()
    b = bm25 / top if top > 0 else bm25
    return (1.0 - weight) * b + weight * lsa
