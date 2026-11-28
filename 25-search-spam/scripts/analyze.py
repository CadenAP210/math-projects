"""Every number in the README and on the page comes from here.

    python3 scripts/analyze.py            → results/metrics.json, results/analyze.log, data/web/*

Search: TF-IDF vs BM25 vs tuned BM25 vs LSA vs BM25 + LSA on Cranfield and SciFact, scored by nDCG@10 and
friends, with paired randomization tests. Parameters (BM25's k1 and b, LSA's rank and blend weight) are chosen
on tuning queries only: SciFact's train claims, and Cranfield's odd-numbered queries (results on the even ones
are reported as held out).

Spam: Naive Bayes vs logistic regression on the SMS Spam Collection, by 10-fold stratified cross-validation and
on one fixed 80/20 split for the curves, the confusion matrices and the word lists.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sift import classify as C  # noqa: E402
from sift import data, lsa as L, metrics as M  # noqa: E402
from sift import index as I  # noqa: E402

RESULTS, WEB = ROOT / "results", ROOT / "data" / "web"
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def r4(x):
    return round(float(x), 4)


# ---------------------------------------------------------------- search


def run_queries(idx, c, qs, scorer, k=100):
    out = {}
    for q in qs:
        ranked = [idx.ids[i] for i in I.top_k(scorer(c["queries"][q]), k)]
        rel = c["qrels"][q]
        out[q] = {"ndcg10": M.ndcg(ranked, rel, 10), "ndcg5": M.ndcg(ranked, rel, 5),
                  "ap": M.average_precision(ranked, rel), "p10": M.precision_at(ranked, rel, 10),
                  "r100": M.recall_at(ranked, rel, 100)}
    return out


def summary(per_query: dict) -> dict:
    keys = next(iter(per_query.values())).keys()
    return {m: r4(np.mean([v[m] for v in per_query.values()])) for m in keys}


def search_collection(c: dict) -> dict:
    t0 = time.time()
    idx = I.build(data.documents(c), c["ids"])
    log(f"\n== {c['name']}: {idx.n_docs} documents, {len(idx.vocab)} terms, {len(idx.doc)} postings, "
        f"built in {time.time() - t0:.2f} s")
    tune, ev = data.tune_queries(c), data.eval_queries(c)
    held = [q for q in ev if q not in set(tune)]
    log(f"   {len(c['queries'])} queries with judgements; tuning on {len(tune)}, reporting on {len(ev)} "
        f"({len(held)} not used for tuning)")

    def nd10(scorer, qs):
        return float(np.mean([v["ndcg10"] for v in run_queries(idx, c, qs, scorer, 10).values()]))

    # BM25 grid on the tuning queries.
    k1s, bs = [0.4, 0.6, 0.9, 1.2, 1.5, 2.0, 2.5], [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
    grid = [[nd10(lambda q, k1=k1, b=b: I.bm25_scores(idx, q, k1, b), tune) for b in bs] for k1 in k1s]
    g = np.array(grid)
    i, j = np.unravel_index(np.argmax(g), g.shape)
    k1, b = k1s[i], bs[j]
    log(f"   BM25 grid on tuning queries: best k1={k1} b={b} nDCG@10 {g[i, j]:.4f} "
        f"(default 1.2/0.75: {g[k1s.index(1.2), bs.index(0.75)]:.4f})")

    # LSA: one SVD at the largest rank, then truncate.
    t0 = time.time()
    A = L.term_doc_matrix(idx)
    kmax = 300
    U, s, Vt, resid, steps = L.gkl_svd(A, kmax)
    svd_time = time.time() - t0
    lsa = L.Lsa(U, s, Vt, np.zeros(0), idx)
    log(f"   SVD rank {kmax}: {steps} Lanczos steps, {svd_time:.1f} s, max ‖Aᵀu − σv‖ {resid.max():.1e}, "
        f"σ₁ {s[0]:.3f}, σ_{kmax} {s[-1]:.3f}")
    ranks = [25, 50, 100, 150, 200, 300]
    weights = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    lsa_alone = {k: nd10(lambda q, k=k: lsa.scores(q, k), tune) for k in ranks}
    fusion = [[nd10(lambda q, k=k, w=w: L.fuse(I.bm25_scores(idx, q, k1, b), lsa.scores(q, k), w), tune)
               for w in weights] for k in ranks]
    f = np.array(fusion)
    fi, fj = np.unravel_index(np.argmax(f), f.shape)
    rank, weight = ranks[fi], weights[fj]
    log(f"   LSA alone on tuning queries: " + ", ".join(f"k={k} {v:.4f}" for k, v in lsa_alone.items()))
    log(f"   BM25 + LSA best on tuning queries: rank {rank}, weight {weight}, nDCG@10 {f[fi, fj]:.4f}")

    systems = {
        "tfidf": lambda q: I.tfidf_scores(idx, q),
        "bm25": lambda q: I.bm25_scores(idx, q),
        "bm25_tuned": lambda q: I.bm25_scores(idx, q, k1, b),
        "lsa": lambda q: lsa.scores(q, rank),
        "bm25_lsa": lambda q: L.fuse(I.bm25_scores(idx, q, k1, b), lsa.scores(q, rank), weight),
    }
    per = {name: run_queries(idx, c, ev, fn) for name, fn in systems.items()}
    table = {name: summary(v) for name, v in per.items()}
    held_table = {name: summary({q: v[q] for q in held}) for name, v in per.items()} if held else None

    def p(a, bname, qs=ev):
        return M.randomization_test([per[a][q]["ndcg10"] for q in qs], [per[bname][q]["ndcg10"] for q in qs])

    tests = {"bm25_vs_tfidf": p("bm25", "tfidf"), "bm25_lsa_vs_bm25_tuned": p("bm25_lsa", "bm25_tuned"),
             "lsa_vs_bm25": p("lsa", "bm25"), "bm25_tuned_vs_bm25": p("bm25_tuned", "bm25")}
    if held:
        tests["held_bm25_lsa_vs_bm25_tuned"] = p("bm25_lsa", "bm25_tuned", held)
        tests["held_bm25_vs_tfidf"] = p("bm25", "tfidf", held)
    for name in systems:
        log(f"   {name:11s} " + "  ".join(f"{m} {v:.4f}" for m, v in table[name].items())
            + (f"   | held out nDCG@10 {held_table[name]['ndcg10']:.4f}" if held_table else ""))
    log("   randomization tests (nDCG@10): " + ", ".join(f"{k} p={v:.4f}" for k, v in tests.items()))
    wins = {
        "bm25_over_tfidf": [int(sum(per["bm25"][q]["ndcg10"] > per["tfidf"][q]["ndcg10"] + 1e-12 for q in ev)),
                            int(sum(per["bm25"][q]["ndcg10"] < per["tfidf"][q]["ndcg10"] - 1e-12 for q in ev))],
        "fusion_over_bm25": [int(sum(per["bm25_lsa"][q]["ndcg10"] > per["bm25_tuned"][q]["ndcg10"] + 1e-12 for q in ev)),
                             int(sum(per["bm25_lsa"][q]["ndcg10"] < per["bm25_tuned"][q]["ndcg10"] - 1e-12 for q in ev))],
    }
    log(f"   per-query wins/losses: {wins}")

    # Relevant documents BM25 leaves outside its top 10 that the blend lifts into the top 10, and how many of the
    # query's terms they contain.
    lifted = []
    for q in ev:
        text = c["queries"][q]
        qterms = sorted(set(I.tokenize(text)))
        bm = systems["bm25_tuned"](text)
        fu = systems["bm25_lsa"](text)
        top_b, top_f = list(I.top_k(bm, 10)), list(I.top_k(fu, 10))
        order_b = np.argsort(-bm, kind="stable")
        rank_b = np.empty(len(bm), int)
        rank_b[order_b] = np.arange(1, len(bm) + 1)
        for d in top_f:
            did = idx.ids[d]
            if c["qrels"][q].get(did, 0) > 0 and d not in top_b:
                doc_terms = set(I.tokenize(data.documents(c)[d]))
                lifted.append({"qid": q, "query": text, "doc": did, "title": c["titles"][d][:160],
                               "rank_bm25": int(rank_b[d]) if bm[d] > 0 else None, "rank_fused": top_f.index(d) + 1,
                               "gain": c["qrels"][q][did], "shared": [t for t in qterms if t in doc_terms],
                               "missing": [t for t in qterms if t not in doc_terms]})
    pushed_out = 0
    for q in ev:
        text = c["queries"][q]
        top_b = set(I.top_k(systems["bm25_tuned"](text), 10))
        top_f = set(I.top_k(systems["bm25_lsa"](text), 10))
        pushed_out += sum(1 for d in top_b - top_f if c["qrels"][q].get(idx.ids[d], 0) > 0)
    lifted.sort(key=lambda r: (len(r["shared"]), -(r["rank_bm25"] or 10**6)))
    log(f"   relevant documents the blend lifts into the top 10 from outside BM25's: {len(lifted)} "
        f"(and {pushed_out} pushed out); fewest shared terms: "
        + "; ".join(f"q{r['qid']} doc {r['doc']} shares {len(r['shared'])}/{len(r['shared']) + len(r['missing'])}, "
                    f"BM25 rank {r['rank_bm25']} → {r['rank_fused']}" for r in lifted[:3]))

    probe = (["aircraft", "boundari", "heat", "shock", "buckl", "wing", "hyperson"] if c["name"] == "cranfield"
             else ["cancer", "vaccin", "obes", "diabet", "mitochondri", "malaria"])
    neigh = {t: [[n, r4(v)] for n, v in lsa.neighbours(t, 8, rank)] for t in probe if t in idx.vocab}
    for t, n in neigh.items():
        log(f"   near {t!r}: " + ", ".join(x for x, _ in n))

    return {
        "docs": idx.n_docs, "terms": len(idx.vocab), "postings": int(len(idx.doc)),
        "avg_len": r4(idx.length.mean()), "queries_eval": len(ev), "queries_tune": len(tune), "queries_held": len(held),
        "judgements": int(sum(len(c["qrels"][q]) for q in ev)),
        "bm25_grid": {"k1": k1s, "b": bs, "ndcg10": [[r4(x) for x in row] for row in grid]},
        "bm25_best": {"k1": k1, "b": b},
        "lsa": {"steps": steps, "seconds": round(svd_time, 2), "resid": float(resid.max()), "kmax": kmax,
                "sigma": [r4(x) for x in s], "alone": {str(k): r4(v) for k, v in lsa_alone.items()},
                "fusion": {"ranks": ranks, "weights": weights, "ndcg10": [[r4(x) for x in row] for row in fusion]},
                "rank": rank, "weight": weight, "neighbours": neigh},
        "table": table, "held_table": held_table, "tests": {k: r4(v) for k, v in tests.items()}, "wins": wins,
        "per_query": {name: {q: r4(v[q]["ndcg10"]) for q in ev} for name, v in per.items()},
        "lifted": lifted[:40], "lifted_count": len(lifted), "pushed_out": pushed_out,
    }, idx, lsa


def export_lsa(name: str, idx, lsa: L.Lsa, rank: int, min_df: int) -> dict:
    """int8 term and document vectors (one scale per row) for the page's precomputed LSA."""
    keep = np.flatnonzero(idx.df >= min_df)
    T = lsa.U[keep, :rank]
    D = lsa.doc_vec_k(rank)

    def q8(X):
        scale = np.abs(X).max(1, keepdims=True) / 127.0
        scale[scale == 0] = 1.0
        return np.round(X / scale).astype(np.int8), scale[:, 0].astype(np.float32)

    Tq, ts = q8(T)
    Dq, ds = q8(D)
    inv = {v: t for t, v in idx.vocab.items()}
    with open(WEB / f"lsa_{name}.bin", "wb") as f:
        for arr in (Tq, ts, Dq, ds):
            f.write(arr.tobytes())
    (WEB / f"lsa_{name}_terms.txt").write_text("\n".join(inv[i] for i in keep))
    err = np.abs(Dq * ds[:, None] - D).max()
    log(f"   exported LSA {name}: {len(keep)} terms × {rank}, {idx.n_docs} documents, int8 max error {err:.4f}")
    return {"terms": int(len(keep)), "rank": rank, "docs": idx.n_docs, "min_df": min_df}


# ---------------------------------------------------------------- spam


def spam() -> dict:
    msgs, y = data.sms()
    y = np.array(y)
    toks = C.tokenize_all(msgs)
    log(f"\n== SMS spam: {len(y)} messages, {y.sum()} spam ({y.mean():.1%})")

    # 10-fold stratified cross-validation; vocabulary from the training folds only.
    K = 10
    rng = np.random.default_rng(0)
    fold = np.zeros(len(y), int)
    for c in (0, 1):
        ii = rng.permutation(np.flatnonzero(y == c))
        fold[ii] = np.arange(len(ii)) % K
    lam = 1e-5
    cv = {"nb": [], "lr": [], "nb_ap": [], "lr_ap": [], "nb_f1": [], "lr_f1": []}
    alphas = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    lams = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6]
    sweep_nb = {a: [] for a in alphas}
    sweep_lr = {l: [] for l in lams}
    t0 = time.time()
    for f in range(K):
        tr, te = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        voc = C.build_vocab([toks[i] for i in tr])
        X = C.counts(toks, voc)
        Xtr, Xte = X.rows(tr), X.rows(te)
        F = C.lr_features(X)
        Ftr, Fte = F.rows(tr), F.rows(te)
        for a in alphas:
            s = C.fit_nb(Xtr, y[tr], a).log_odds(Xte)
            sweep_nb[a].append(M.auc(*M.roc_curve(y[te], s)[:2]))
        for l in lams:
            s = C.fit_logistic(Ftr, y[tr], lam=l, tol=1e-6).log_odds(Fte)
            sweep_lr[l].append(M.auc(*M.roc_curve(y[te], s)[:2]))
        nb = C.fit_nb(Xtr, y[tr], 1.0)
        lr = C.fit_logistic(Ftr, y[tr], lam=lam, tol=1e-6)
        for name, model, Z in (("nb", nb, Xte), ("lr", lr, Fte)):
            s = model.log_odds(Z)
            cv[name].append(M.auc(*M.roc_curve(y[te], s)[:2]))
            cv[name + "_ap"].append(M.pr_average_precision(y[te], s))
            cv[name + "_f1"].append(M.confusion(y[te], s > 0)["f1"])
    log(f"   10-fold CV ({time.time() - t0:.1f} s): NB (α=1) AUC {np.mean(cv['nb']):.4f} ± {np.std(cv['nb']):.4f}, "
        f"AP {np.mean(cv['nb_ap']):.4f}, F1 {np.mean(cv['nb_f1']):.4f}; LR (λ={lam:g}) AUC {np.mean(cv['lr']):.4f} "
        f"± {np.std(cv['lr']):.4f}, AP {np.mean(cv['lr_ap']):.4f}, F1 {np.mean(cv['lr_f1']):.4f}")
    log("   NB α sweep AUC: " + ", ".join(f"{a:g} {np.mean(v):.4f}" for a, v in sweep_nb.items()))
    log("   LR λ sweep AUC: " + ", ".join(f"{l:g} {np.mean(v):.4f}" for l, v in sweep_lr.items()))
    lr_better = int(sum(a > b for a, b in zip(cv["lr"], cv["nb"])))
    p_cv = M.randomization_test(np.array(cv["lr"]), np.array(cv["nb"]))
    log(f"   LR beats NB on AUC in {lr_better}/{K} folds (sign-flip p={p_cv:.4f})")

    # One fixed 80/20 split for the pictures.
    te = np.concatenate([rng.choice(np.flatnonzero(y == c), int(round(0.2 * (y == c).sum())), replace=False)
                         for c in (0, 1)])
    te.sort()
    tr = np.setdiff1d(np.arange(len(y)), te)
    voc = C.build_vocab([toks[i] for i in tr])
    X = C.counts(toks, voc)
    F = C.lr_features(X)
    nb = C.fit_nb(X.rows(tr), y[tr], 1.0)
    t0 = time.time()
    lr = C.fit_logistic(F.rows(tr), y[tr], lam=lam, tol=1e-7)
    lr_time = time.time() - t0
    s_nb, s_lr = nb.log_odds(X.rows(te)), lr.log_odds(F.rows(te))
    curves = {}
    for name, s in (("nb", s_nb), ("lr", s_lr)):
        fpr, tpr, _ = M.roc_curve(y[te], s)
        rec, prec, _ = M.pr_curve(y[te], s)
        curves[name] = {"auc": r4(M.auc(fpr, tpr)), "ap": r4(M.pr_average_precision(y[te], s)),
                        "roc": [[r4(a), r4(b)] for a, b in zip(fpr, tpr)],
                        "pr": [[r4(a), r4(b)] for a, b in zip(rec, prec)],
                        "confusion": M.confusion(y[te], s > 0)}
        cm = curves[name]["confusion"]
        log(f"   split {name}: AUC {curves[name]['auc']:.4f} AP {curves[name]['ap']:.4f}  tp {cm['tp']} fp {cm['fp']} "
            f"fn {cm['fn']} tn {cm['tn']}  precision {cm['precision']:.3f} recall {cm['recall']:.3f}")
    # A filter is judged by how much spam it lets through when real messages must almost never be lost.
    for name, s in (("nb", s_nb), ("lr", s_lr)):
        fpr, tpr, thr = M.roc_curve(y[te], s)
        i = np.searchsorted(fpr, 0.0, side="right") - 1
        curves[name]["recall_at_zero_fp"] = r4(tpr[i])
        j = np.searchsorted(fpr, 0.01, side="right") - 1
        curves[name]["recall_at_1pct_fp"] = r4(tpr[j])
        log(f"   {name}: spam caught with no real message flagged {tpr[i]:.3f}; with 1% flagged {tpr[j]:.3f}")
    log(f"   LR on the split: {lr.history[-1][0]} iterations, {lr_time:.2f} s, final gradient norm {lr.history[-1][2]:.1e}")

    # The words.
    nbw, lrw = nb.weights, lr.weights
    df = np.bincount(X.rows(tr).col, minlength=len(voc.terms))
    ok = df >= 5
    def top(w, sign, n=25):
        order = np.argsort(-sign * np.where(ok, w, -sign * np.inf))[:n]
        return [[voc.terms[i], r4(w[i]), int(df[i])] for i in order]
    words = {"nb_spam": top(nbw, 1), "nb_ham": top(nbw, -1), "lr_spam": top(lrw, 1), "lr_ham": top(lrw, -1)}
    log("   NB most spam-indicating: " + ", ".join(w for w, _, _ in words["nb_spam"][:15]))
    log("   LR most spam-indicating: " + ", ".join(w for w, _, _ in words["lr_spam"][:15]))
    log("   NB most ham-indicating: " + ", ".join(w for w, _, _ in words["nb_ham"][:15]))

    # Mistakes on the split, for the page.
    mistakes = []
    for k, i in enumerate(te):
        pn, pl = s_nb[k] > 0, s_lr[k] > 0
        if pn != y[i] or pl != y[i]:
            mistakes.append({"text": msgs[i], "spam": int(y[i]), "nb": r4(s_nb[k]), "lr": r4(s_lr[k])})
    log(f"   messages either model gets wrong on the split: {len(mistakes)}")

    # Calibration: NB's independence assumption makes it overconfident.
    def calib(s):
        p = 1 / (1 + np.exp(-s))
        bins = np.linspace(0, 1, 11)
        out = []
        for a, b in zip(bins[:-1], bins[1:]):
            m = (p >= a) & (p < b if b < 1 else p <= b)
            if m.sum():
                out.append([r4(p[m].mean()), r4(y[te][m].mean()), int(m.sum())])
        return out
    extreme_nb = float(np.mean(np.abs(s_nb) > np.log(1e6)))
    extreme_lr = float(np.mean(np.abs(s_lr) > np.log(1e6)))
    log(f"   messages given odds beyond a million to one: NB {extreme_nb:.1%}, LR {extreme_lr:.1%}")

    return {
        "messages": len(y), "spam": int(y.sum()), "vocab_split": len(voc.terms), "folds": K, "lambda": lam,
        "cv": {k: [r4(x) for x in v] for k, v in cv.items()},
        "cv_mean": {k: r4(np.mean(v)) for k, v in cv.items()}, "cv_sd": {k: r4(np.std(v)) for k, v in cv.items()},
        "lr_better_folds": lr_better, "p_cv": r4(p_cv),
        "alpha_sweep": {str(a): r4(np.mean(v)) for a, v in sweep_nb.items()},
        "lambda_sweep": {str(l): r4(np.mean(v)) for l, v in sweep_lr.items()},
        "split": {"train": int(len(tr)), "test": int(len(te)), "test_spam": int(y[te].sum())},
        "curves": curves, "words": words, "mistakes": mistakes[:60], "mistake_count": len(mistakes),
        "calibration": {"nb": calib(s_nb), "lr": calib(s_lr)}, "extreme": {"nb": r4(extreme_nb), "lr": r4(extreme_lr)},
        "lr_history": [[int(k), float(f), float(g)] for k, f, g in lr.history],
        "lr_seconds": round(lr_time, 2),
        # log odds on the held-out fifth, for the page's threshold slider
        "split_scores": {"y": [int(v) for v in y[te]], "nb": [round(float(v), 3) for v in s_nb],
                         "lr": [round(float(v), 3) for v in s_lr]},
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    out = {"search": {}}
    for c in (data.cranfield(), data.scifact()):
        res, idx, lsa = search_collection(c)
        res["export"] = export_lsa(c["name"], idx, lsa, res["lsa"]["rank"], min_df=2 if c["name"] == "scifact" else 1)
        out["search"][c["name"]] = res
    out["spam"] = spam()
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=1))
    page = json.loads(json.dumps(out))
    for c in page["search"].values():
        c.pop("per_query")
    page["search_scatter"] = {n: {s: list(out["search"][n]["per_query"][s].values()) for s in ("tfidf", "bm25", "bm25_tuned", "bm25_lsa")}
                              for n in out["search"]}
    (WEB / "metrics.json").write_text(json.dumps(page, separators=(",", ":")))
    (RESULTS / "analyze.log").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
