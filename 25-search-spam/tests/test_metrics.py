import math

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, ndcg_score, roc_auc_score

from sift import metrics as M


def test_ndcg_hand_example():
    qrels = {"a": 3, "b": 2, "c": 1}
    ranked = ["b", "x", "a"]
    dcg = (2**2 - 1) / 1 + 0 + (2**3 - 1) / 2
    ideal = (2**3 - 1) / 1 + (2**2 - 1) / math.log2(3) + 1 / 2
    assert M.ndcg(ranked, qrels, 3) == pytest.approx(dcg / ideal)
    assert M.ndcg(["a", "b", "c"], qrels, 10) == pytest.approx(1.0)
    assert M.ndcg(["x"], qrels, 10) == 0.0


def test_ndcg_matches_sklearn_exponential_gain():
    rng = np.random.default_rng(1)
    for _ in range(20):
        rel = rng.integers(0, 4, 30)
        score = rng.standard_normal(30)
        ids = [str(i) for i in range(30)]
        ranked = [ids[i] for i in np.argsort(-score)]
        qrels = {ids[i]: int(r) for i, r in enumerate(rel) if r > 0}
        if not qrels:
            continue
        sk = ndcg_score([2.0**rel - 1], [score], k=10)
        assert M.ndcg(ranked, qrels, 10) == pytest.approx(sk, abs=1e-12)


def test_average_precision():
    assert M.average_precision(["a", "x", "b"], {"a": 1, "b": 1, "c": 1}) == pytest.approx((1 + 2 / 3) / 3)


def test_auc_and_ap_match_sklearn_with_ties():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    s = np.round(rng.standard_normal(400) + y, 1)     # many ties
    fpr, tpr, _ = M.roc_curve(y, s)
    assert M.auc(fpr, tpr) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert M.pr_average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_randomization_test():
    a = np.array([0.5, 0.6, 0.7, 0.8])
    assert M.randomization_test(a, a) == 1.0
    rng = np.random.default_rng(0)
    b = rng.random(200)
    assert M.randomization_test(b + 0.1, b) < 0.001


def test_confusion():
    c = M.confusion([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 1, 1)
    assert c["precision"] == pytest.approx(2 / 3) and c["recall"] == pytest.approx(2 / 3)
