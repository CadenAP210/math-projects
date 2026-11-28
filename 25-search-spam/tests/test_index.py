import math
from collections import Counter

import numpy as np
import pytest

from sift import data
from sift import index as I

DOCS = ["the wing in a slipstream", "slipstream lift on a swept wing wing", "heat transfer in a laminar boundary layer",
        "boundary layer heat heat heat", "supersonic flow over a cone", "laminar flow"]


def dense(docs):
    toks = [I.tokenize(d) for d in docs]
    vocab = sorted({t for ts in toks for t in ts})
    tf = np.array([[Counter(ts)[t] for t in vocab] for ts in toks], float)
    return vocab, tf


def test_postings_match_brute_force():
    idx = I.build(DOCS)
    vocab, tf = dense(DOCS)
    for j, t in enumerate(vocab):
        docs, counts = idx.postings(t)
        assert list(docs) == list(np.flatnonzero(tf[:, j]))
        assert list(counts) == list(tf[tf[:, j] > 0, j])
    assert list(idx.length) == list(tf.sum(1))


@pytest.mark.parametrize("query", ["wing slipstream", "heat heat boundary", "laminar flow cone", "nothing here"])
def test_tfidf_is_cosine_of_ltc_vectors(query):
    idx = I.build(DOCS)
    vocab, tf = dense(DOCS)
    N, df = len(DOCS), (tf > 0).sum(0)
    idf = np.log(N / df)
    D = np.where(tf > 0, 1 + np.log(np.maximum(tf, 1)), 0) * idf
    qc = Counter(I.tokenize(query))
    q = np.array([(1 + math.log(qc[t])) * idf[j] if qc[t] else 0 for j, t in enumerate(vocab)])
    expect = np.zeros(N)
    if np.linalg.norm(q) > 0:
        nd = np.linalg.norm(D, axis=1)
        expect = np.where(nd > 0, D @ q / (nd * np.linalg.norm(q)), 0)
    assert np.allclose(I.tfidf_scores(idx, query), expect, atol=1e-12)


@pytest.mark.parametrize("k1,b", [(1.2, 0.75), (2.0, 0.0), (0.5, 1.0)])
def test_bm25_matches_formula(k1, b):
    idx = I.build(DOCS)
    vocab, tf = dense(DOCS)
    N, df = len(DOCS), (tf > 0).sum(0)
    L, avg = tf.sum(1), tf.sum(1).mean()
    query = "heat boundary layer wing wing"
    qc = Counter(I.tokenize(query))
    expect = np.zeros(N)
    for j, t in enumerate(vocab):
        if qc[t]:
            idf = math.log(1 + (N - df[j] + 0.5) / (df[j] + 0.5))
            expect += qc[t] * idf * tf[:, j] * (k1 + 1) / (tf[:, j] + k1 * (1 - b + b * L / avg))
    got = I.bm25_scores(idx, query, k1, b)
    assert np.allclose(got, expect, atol=1e-12)
    for d in range(N):
        assert sum(c for *_, c in I.explain_bm25(idx, query, d, k1, b)) == pytest.approx(got[d], abs=1e-12)


def test_bm25_saturates_and_penalises_length():
    idx = I.build(["wing"] * 1 + ["wing wing wing wing wing wing wing wing"] + ["wing " + "panel " * 20])
    s = I.bm25_scores(idx, "wing")
    assert s[1] > s[0] > s[2]
    assert s[1] < 2.2 / 1.0 * s.max()     # bounded by (k1 + 1) idf


def test_top_k_order_and_ties():
    s = np.array([0.5, 2.0, 2.0, 0.1, 3.0])
    assert list(I.top_k(s, 3)) == [4, 1, 2]
    assert list(I.top_k(s, 10)) == [4, 1, 2, 0, 3]


def test_collections_load():
    c = data.cranfield()
    assert len(c["ids"]) == 1400 and len(c["qrels"]) == 225
    assert sum(len(v) for v in c["qrels"].values()) == 1612
    assert set(g for v in c["qrels"].values() for g in v.values()) == {1, 2, 3, 4}
    s = data.scifact()
    assert len(s["ids"]) == 5183 and len(data.eval_queries(s)) == 300
    assert not set(data.eval_queries(s)) & set(data.tune_queries(s))
    msgs, y = data.sms()
    assert len(msgs) == 5574 and sum(y) == 747
