import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bridge():
    # loaded by path: other projects also have a package called `web`
    spec = importlib.util.spec_from_file_location("bridge25", ROOT / "web" / "bridge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_search_endpoints(bridge):
    w = bridge.warm_search("cranfield")
    assert w["docs"] == 1400
    for method in ("tfidf", "bm25", "blend", "lsa"):
        r = bridge.search("cranfield", "heat transfer in a laminar boundary layer", method)
        assert len(r["results"]) == 10
        s = [x["score"] for x in r["results"]]
        assert s == sorted(s, reverse=True)
    qid, text = bridge.examples("cranfield")[0]
    r = bridge.search("cranfield", text, "bm25", qid=qid)
    assert 0 <= r["ndcg10"] <= 1 and r["relevant"] > 0
    d = bridge.document("cranfield", r["results"][0]["id"], text)
    assert any(hit for _, hit in d["text"])
    near = [t for t, *_ in bridge.neighbours("cranfield", "heating")["near"]]
    assert "transfer" in near


def test_precomputed_lsa_matches_fresh_svd(bridge):
    from sift import data, index as I, lsa as L
    k = bridge._corpus("cranfield")
    rank = bridge.metrics()["search"]["cranfield"]["lsa"]["rank"]
    fresh = L.fit(k["idx"], rank)
    queries = data.cranfield()["queries"]
    for qid in ("5", "50", "150"):
        a, b = fresh.scores(queries[qid]), k["lsa"].scores(queries[qid])
        # int8 vectors: cosines move by about 1e-3 on average, and the top ten barely changes
        assert abs(a - b).mean() < 0.005
        assert len(set(I.top_k(a, 10)) & set(I.top_k(b, 10))) >= 8


def test_spam_endpoints(bridge):
    r = bridge.classify("WINNER! Claim your £900 prize now, call 09061701461")
    assert r["nb"]["p"] > 0.99 and r["lr"]["p"] > 0.9
    assert abs(r["nb"]["bias"] + sum(x["nb"] for x in r["rows"]) - r["nb"]["log_odds"]) < 1e-9
    r = bridge.classify("ok see you at dinner later")
    assert r["nb"]["p"] < 0.01 and r["lr"]["p"] < 0.1
    out = json.loads(bridge.dispatch("classify", json.dumps({"text": "hello"})))
    assert "tokens" in out
