"""Measuring a ranking and a classifier.

Ranking: nDCG@k with the exponential gain 2^rel − 1 (so a "complete answer" counts far more than a "minimum
interest" one), discounted by log2(rank + 1) and divided by the best possible DCG for that query. Also average
precision, P@k and recall@k, and a paired randomization test for whether one ranker really beats another.

Classification: ROC curve and its area, precision-recall curve and average precision, confusion matrix.
"""

from __future__ import annotations

import numpy as np


def dcg(gains: np.ndarray, k: int) -> float:
    g = np.asarray(gains, float)[:k]
    return float(((2.0**g - 1.0) / np.log2(np.arange(2, len(g) + 2))).sum())


def ndcg(ranked_ids, qrels: dict, k: int = 10) -> float:
    gains = [qrels.get(d, 0) for d in ranked_ids[:k]]
    ideal = sorted(qrels.values(), reverse=True)
    best = dcg(ideal, k)
    return dcg(gains, k) / best if best > 0 else 0.0


def average_precision(ranked_ids, qrels: dict) -> float:
    rel = set(d for d, g in qrels.items() if g > 0)
    if not rel:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranked_ids, start=1):
        if d in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def precision_at(ranked_ids, qrels: dict, k: int) -> float:
    return sum(1 for d in ranked_ids[:k] if qrels.get(d, 0) > 0) / k


def recall_at(ranked_ids, qrels: dict, k: int) -> float:
    rel = [d for d, g in qrels.items() if g > 0]
    return sum(1 for d in ranked_ids[:k] if qrels.get(d, 0) > 0) / len(rel) if rel else 0.0


def randomization_test(a: np.ndarray, b: np.ndarray, n: int = 20000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a − b) = 0 with paired per-query scores (Smucker, Allan and Carterette 2007):
    under the null each query's pair of scores is equally likely either way round, so flip signs at random."""
    d = np.asarray(a, float) - np.asarray(b, float)
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())


# ---------------------------------------------------------------- classifiers


def roc_curve(y: np.ndarray, score: np.ndarray):
    """False and true positive rates at every distinct threshold, highest threshold first (ties grouped)."""
    y, score = np.asarray(y), np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y, s = y[order], score[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    P, N = y.sum(), len(y) - y.sum()
    return np.r_[0.0, fp / N], np.r_[0.0, tp / P], np.r_[np.inf, s[distinct]]


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the curve by the trapezoid rule (exactly the Mann–Whitney U statistic with ties as half)."""
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def pr_curve(y: np.ndarray, score: np.ndarray):
    y, score = np.asarray(y), np.asarray(score, float)
    order = np.argsort(-score, kind="mergesort")
    y, s = y[order], score[order]
    distinct = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[distinct]
    pred = distinct + 1
    return tp / y.sum(), tp / pred, s[distinct]


def pr_average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Σ (R_k − R_{k−1}) P_k, the step-wise area under the precision-recall curve (no interpolation)."""
    r, p, _ = pr_curve(y, score)
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp = int((y & pred).sum()), int((~y & pred).sum())
    fn, tn = int((y & ~pred).sum()), int((~y & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "accuracy": (tp + tn) / len(y)}
