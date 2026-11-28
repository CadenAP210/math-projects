import gzip
from pathlib import Path

from sift.porter import stem
from sift.text import sms_tokens, terms

HERE = Path(__file__).parent


def test_porter_matches_official_vocabulary():
    voc = gzip.open(HERE / "porter_voc.txt.gz", "rt").read().split()
    out = gzip.open(HERE / "porter_output.txt.gz", "rt").read().split()
    assert len(voc) == len(out) == 23531
    bad = [(w, o, stem(w)) for w, o in zip(voc, out) if stem(w) != o]
    assert bad == []


def test_porter_paper_examples():
    for w, s in [("caresses", "caress"), ("ponies", "poni"), ("hopping", "hop"), ("filing", "file"),
                 ("relational", "relat"), ("generalization", "gener"), ("adjustable", "adjust"),
                 ("controlling", "control"), ("rolling", "roll"), ("conflated", "conflat")]:
        assert stem(w) == s


def test_terms_drop_stopwords_and_stem():
    assert terms("What are the effects of heated wings?") == ["effect", "heat", "wing"]


def test_sms_placeholders():
    t = sms_tokens("WINNER!! Call 09061701461 now, claim £900 at www.prize.com or txt WIN to 87121")
    for tok in ("<phone>", "<money>", "<url>", "<shortcode>", "<caps>", "!", "claim", "txt"):
        assert tok in t
    assert "09061701461" not in " ".join(t)
    assert sms_tokens("ok see you later") == ["ok", "see", "you", "later"]
