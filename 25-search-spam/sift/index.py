"""An inverted index, and ranking by TF-IDF cosine similarity and by BM25.

The index stores, for every term, the list of documents containing it and how often (its postings), packed
CSR-style: the postings of term t are doc[ptr[t]:ptr[t+1]] and tf[ptr[t]:ptr[t+1]]. Scoring is
term-at-a-time: for each query term, walk its postings and add that term's contribution to an accumulator per
document. Only documents sharing a term with the query are ever touched.

TF-IDF (SMART "ltc" on both sides). A term occurring tf times in a document weighs (1 + ln tf) · idf, with
idf = ln(N / df); each document vector is scaled to unit length, the query vector too, and the score is their
dot product, i.e. the cosine of the angle between them.

BM25 (Robertson and Zaragoza 2009, with Lucene's always-positive idf):

    score(q, d) = Σ_{t ∈ q} qtf_t · idf_t · tf_{t,d} (k1 + 1) / (tf_{t,d} + k1 (1 − b + b · |d| / avgdl))
    idf_t = ln(1 + (N − df_t + 0.5) / (df_t + 0.5))

The tf term saturates (a 10th mention adds far less than the 2nd) and b sets how much long documents are
discounted for being long.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .text import terms as tokenize


@dataclass
class Index:
    vocab: dict          # term → id
    ptr: np.ndarray      # (V + 1,) postings offsets
    doc: np.ndarray      # postings: document numbers, sorted within each term
    tf: np.ndarray       # postings: term counts
    df: np.ndarray       # (V,) document frequency
    length: np.ndarray   # (N,) document length in terms
    ids: list            # external document ids
    norm_ltc: np.ndarray  # (N,) length of each document's ltc vector

    @property
    def n_docs(self) -> int:
        return len(self.length)

    def postings(self, term: str):
        t = self.vocab.get(term)
        if t is None:
            return np.zeros(0, np.int64), np.zeros(0, np.float64)
        return self.doc[self.ptr[t] : self.ptr[t + 1]], self.tf[self.ptr[t] : self.ptr[t + 1]]

    def idf(self, kind: str = "ltc") -> np.ndarray:
        N, df = self.n_docs, self.df.astype(float)
        if kind == "bm25":
            return np.log(1.0 + (N - df + 0.5) / (df + 0.5))
        return np.log(N / df)


def build(texts: list[str], ids: list[str] | None = None, analyzer=tokenize) -> Index:
    vocab: dict[str, int] = {}
    rows, cols, vals = [], [], []
    length = np.zeros(len(texts), np.int64)
    for d, text in enumerate(texts):
        counts = Counter(analyzer(text))
        length[d] = sum(counts.values())
        for term, c in counts.items():
            t = vocab.setdefault(term, len(vocab))
            rows.append(t)
            cols.append(d)
            vals.append(c)
    rows, cols, vals = np.array(rows, np.int64), np.array(cols, np.int64), np.array(vals, np.float64)
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    V = len(vocab)
    ptr = np.zeros(V + 1, np.int64)
    np.add.at(ptr, rows + 1, 1)
    ptr = np.cumsum(ptr)
    df = np.diff(ptr)
    idx = Index(vocab, ptr, cols, vals, df, length, list(ids) if ids is not None else [str(i) for i in range(len(texts))],
                np.zeros(len(texts)))
    w = (1.0 + np.log(vals)) * idx.idf("ltc")[rows]
    nrm = np.zeros(len(texts))
    np.add.at(nrm, cols, w * w)
    idx.norm_ltc = np.sqrt(nrm)
    return idx


def tfidf_scores(idx: Index, query: str, analyzer=tokenize) -> np.ndarray:
    q = Counter(analyzer(query))
    idf = idx.idf("ltc")
    qw = {t: (1.0 + np.log(c)) * idf[idx.vocab[t]] for t, c in q.items() if t in idx.vocab}
    qn = np.sqrt(sum(v * v for v in qw.values()))
    acc = np.zeros(idx.n_docs)
    if qn == 0:
        return acc
    for t, w in qw.items():
        docs, tf = idx.postings(t)
        acc[docs] += w * (1.0 + np.log(tf)) * idf[idx.vocab[t]]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(idx.norm_ltc > 0, acc / (idx.norm_ltc * qn), 0.0)


def bm25_scores(idx: Index, query: str, k1: float = 1.2, b: float = 0.75, analyzer=tokenize) -> np.ndarray:
    q = Counter(analyzer(query))
    idf = idx.idf("bm25")
    avgdl = idx.length.mean()
    acc = np.zeros(idx.n_docs)
    for t, qtf in q.items():
        if t not in idx.vocab:
            continue
        docs, tf = idx.postings(t)
        denom = tf + k1 * (1.0 - b + b * idx.length[docs] / avgdl)
        acc[docs] += qtf * idf[idx.vocab[t]] * tf * (k1 + 1.0) / denom
    return acc


def explain_bm25(idx: Index, query: str, d: int, k1: float = 1.2, b: float = 0.75, analyzer=tokenize) -> list:
    """Each query term's share of document d's BM25 score: (term, tf, idf, contribution)."""
    out = []
    idf = idx.idf("bm25")
    avgdl = idx.length.mean()
    for t, qtf in Counter(analyzer(query)).items():
        if t not in idx.vocab:
            continue
        docs, tf = idx.postings(t)
        k = np.searchsorted(docs, d)
        f = float(tf[k]) if k < len(docs) and docs[k] == d else 0.0
        c = qtf * idf[idx.vocab[t]] * f * (k1 + 1) / (f + k1 * (1 - b + b * idx.length[d] / avgdl)) if f else 0.0
        out.append((t, f, float(idf[idx.vocab[t]]), float(c)))
    return out


def top_k(scores: np.ndarray, k: int = 10) -> np.ndarray:
    """Indices of the k best scores, best first; ties broken by document order so results are reproducible."""
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.lexsort((part, -scores[part]))]
