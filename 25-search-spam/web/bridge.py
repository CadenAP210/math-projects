"""The web page's entry points. Each takes and returns plain JSON-friendly values.

The page loads the gzipped datasets and builds both indexes in the browser. LSA vectors come precomputed (the
SVD takes seconds natively and far longer in the browser) as int8 with one scale per row; see export_lsa() in
scripts/analyze.py. Both spam filters are trained here, on all 5,574 messages, when the page asks for them.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from sift import classify as C
from sift import data
from sift import index as I
from sift import lsa as L
from sift.text import sms_tokens

HERE = Path(__file__).resolve().parents[1]
_metrics = None
_corpora: dict = {}
_spam = None


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def metrics() -> dict:
    global _metrics
    if _metrics is None:
        _metrics = json.loads((HERE / "data" / "web" / "metrics.json").read_text())
    return _metrics


class _LsaView:
    """Precomputed LSA: int8 term vectors (U_k rows) for a subset of terms and int8 unit document vectors."""

    def __init__(self, name: str, idx: I.Index, info: dict):
        raw = (HERE / "data" / "web" / f"lsa_{name}.bin").read_bytes()
        terms = (HERE / "data" / "web" / f"lsa_{name}_terms.txt").read_text().split("\n")
        V, k, N = info["terms"], info["rank"], info["docs"]
        o = 0
        T = np.frombuffer(raw, np.int8, V * k, o).reshape(V, k); o += V * k
        ts = np.frombuffer(raw, np.float32, V, o); o += 4 * V
        D = np.frombuffer(raw, np.int8, N * k, o).reshape(N, k); o += N * k
        ds = np.frombuffer(raw, np.float32, N, o)
        self.U = T.astype(float) * ts[:, None]
        self.D = D.astype(float) * ds[:, None]
        self.row = {t: i for i, t in enumerate(terms)}
        self.terms = terms
        self.idx = idx
        self.s = np.array(metrics()["search"][name]["lsa"]["sigma"][:k])
        self.df = np.array([idx.df[idx.vocab[t]] for t in terms])

    def query_vec(self, query: str) -> np.ndarray:
        idf = self.idx.idf("ltc")
        q = np.zeros(self.U.shape[1])
        for t, c in __import__("collections").Counter(I.tokenize(query)).items():
            j, r = self.idx.vocab.get(t), self.row.get(t)
            if j is not None and r is not None:
                q += (1.0 + np.log(c)) * idf[j] * self.U[r]
        return q

    def scores(self, query: str) -> np.ndarray:
        q = self.query_vec(query)
        n = np.linalg.norm(q)
        return self.D @ (q / n) if n > 0 else np.zeros(self.D.shape[0])

    def neighbours(self, term: str, n: int = 10, min_df: int = 3):
        r = self.row.get(term)
        if r is None:
            return []
        T = self.U * self.s
        T = T / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
        sim = T @ T[r]
        sim[self.df < min_df] = -np.inf
        sim[r] = -np.inf
        best = np.argsort(-sim)[:n]
        return [[self.terms[i], float(sim[i]), int(self.df[i])] for i in best]


def _corpus(name: str) -> dict:
    if name not in _corpora:
        t0 = time.time()
        c = data.cranfield() if name == "cranfield" else data.scifact()
        docs = data.documents(c)
        idx = I.build(docs, c["ids"])
        m = metrics()["search"][name]
        _corpora[name] = {"c": c, "idx": idx, "docs": docs, "lsa": _LsaView(name, idx, m["export"]),
                          "pos": {d: i for i, d in enumerate(c["ids"])}, "seconds": time.time() - t0}
    return _corpora[name]


def warm_search(name: str = "cranfield") -> dict:
    k = _corpus(name)
    idx = k["idx"]
    return {"docs": idx.n_docs, "terms": len(idx.vocab), "postings": int(len(idx.doc)),
            "seconds": round(k["seconds"], 2)}


def examples(name: str) -> list:
    """The benchmark queries, for the picker."""
    k = _corpus(name)
    c = k["c"]
    return [[q, c["queries"][q]] for q in data.eval_queries(c)]


_WORD = re.compile(r"[A-Za-z0-9]+|[^A-Za-z0-9]+")


def _marked(text: str, qterms: set, limit: int | None = None):
    """Split text into [piece, matched?] runs, marking words whose stem is a query term."""
    out = []
    words = 0
    for piece in _WORD.findall(text):
        hit = False
        if piece[0].isalnum():
            words += 1
            t = I.tokenize(piece)
            hit = bool(t) and t[0] in qterms
        if out and out[-1][1] == hit and not hit:
            out[-1][0] += piece
        else:
            out.append([piece, hit])
        if limit and words >= limit:
            out.append(["…", False])
            break
    return out


def search(name: str, query: str, method: str = "bm25", k1: float = 1.2, b: float = 0.75, weight: float | None = None,
           qid: str | None = None, n: int = 10) -> dict:
    t0 = time.time()
    k = _corpus(name)
    idx, c = k["idx"], k["c"]
    m = metrics()["search"][name]
    if weight is None:
        weight = m["lsa"]["weight"]
    qterms = I.tokenize(query)
    if method == "tfidf":
        s = I.tfidf_scores(idx, query)
    elif method == "lsa":
        s = k["lsa"].scores(query)
    elif method == "blend":
        s = L.fuse(I.bm25_scores(idx, query, k1, b), k["lsa"].scores(query), weight)
    else:
        s = I.bm25_scores(idx, query, k1, b)
    top = I.top_k(s, n)
    rel = c["qrels"].get(qid, {}) if qid else {}
    bm = I.bm25_scores(idx, query, k1, b)
    idf_b = idx.idf("bm25")
    terms = []
    for t in dict.fromkeys(qterms):
        j = idx.vocab.get(t)
        terms.append({"term": t, "df": int(idx.df[j]) if j is not None else 0,
                      "idf": float(idf_b[j]) if j is not None else None})
    results = []
    qset = set(qterms)
    for d in top:
        did = idx.ids[d]
        parts = I.explain_bm25(idx, query, int(d), k1, b)
        results.append({
            "id": did, "title": c["titles"][d], "score": float(s[d]), "bm25": float(bm[d]),
            "length": int(idx.length[d]), "gain": rel.get(did, 0),
            "terms": [[t, f, c_] for t, f, _, c_ in parts],
            "snippet": _marked(c["texts"][d], qset, 40),
        })
    out = {"results": results, "terms": terms, "ms": round(1000 * (time.time() - t0), 1),
           "matching": int((bm > 0).sum()), "avgdl": float(idx.length.mean())}
    if rel:
        from sift import metrics as M
        ranked = [idx.ids[i] for i in I.top_k(s, 100)]
        out["ndcg10"] = M.ndcg(ranked, rel, 10)
        out["relevant"] = len(rel)
        out["found10"] = sum(1 for d in ranked[:10] if rel.get(d, 0) > 0)
    return _clean(out)


def document(name: str, did: str, query: str = "") -> dict:
    k = _corpus(name)
    d = k["pos"][did]
    return {"id": did, "title": k["c"]["titles"][d], "text": _marked(k["c"]["texts"][d], set(I.tokenize(query)))}


def neighbours(name: str, word: str) -> dict:
    k = _corpus(name)
    t = I.tokenize(word)
    if not t:
        return {"stem": None, "near": []}
    near = k["lsa"].neighbours(t[0], 12)
    return _clean({"stem": t[0], "near": near, "df": int(k["idx"].df[k["idx"].vocab[t[0]]]) if t[0] in k["idx"].vocab else 0})


# ---------------------------------------------------------------- spam


def warm_spam() -> dict:
    """Train both filters on all 5,574 messages."""
    global _spam
    if _spam is None:
        t0 = time.time()
        msgs, y = data.sms()
        y = np.array(y)
        toks = C.tokenize_all(msgs)
        voc = C.build_vocab(toks)
        X = C.counts(toks, voc)
        nb = C.fit_nb(X, y, 1.0)
        t1 = time.time()
        lam = metrics()["spam"]["lambda"]
        lr = C.fit_logistic(C.lr_features(X), y, lam=lam, tol=1e-6)
        _spam = {"voc": voc, "nb": nb, "lr": lr, "nb_s": t1 - t0, "lr_s": time.time() - t1,
                 "iters": lr.history[-1][0]}
    return {"vocab": len(_spam["voc"].terms), "nb_seconds": round(_spam["nb_s"], 2),
            "lr_seconds": round(_spam["lr_s"], 2), "iterations": _spam["iters"]}


def classify(text: str) -> dict:
    warm_spam()
    voc, nb, lr = _spam["voc"], _spam["nb"], _spam["lr"]
    toks = sms_tokens(text)
    X = C.counts([toks], voc)
    z_nb = float(nb.log_odds(X)[0])
    z_lr = float(lr.log_odds(C.lr_features(X))[0])
    c_nb = dict(C.contributions(nb, toks, voc))
    c_lr = dict(C.contributions(lr, toks, voc, C.lr_features))
    unknown = sorted({t for t in toks if t not in voc.index})
    rows = sorted(({"token": t, "nb": c_nb.get(t, 0.0), "lr": c_lr.get(t, 0.0)} for t in dict.fromkeys(toks)
                   if t in voc.index), key=lambda r: -abs(r["nb"]) - 10 * abs(r["lr"]))
    return _clean({"tokens": toks, "nb": {"log_odds": z_nb, "p": 1 / (1 + np.exp(-z_nb)), "bias": nb.bias},
                   "lr": {"log_odds": z_lr, "p": 1 / (1 + np.exp(-z_lr)), "bias": lr.bias},
                   "rows": rows, "unknown": unknown})


def dispatch(fn: str, args: str) -> str:
    kwargs = json.loads(args) if args else {}
    return json.dumps(globals()[fn](**kwargs), allow_nan=False)
