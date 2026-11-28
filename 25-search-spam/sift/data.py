"""Reading the three datasets in data/ (see data/ATTRIBUTION.md).

A collection is a dict: ids (list of str), titles, texts, queries {qid: text}, qrels {qid: {docid: gain}} and
for SciFact a train/test split of the queries.
"""

from __future__ import annotations

import gzip
import io
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def _open(path: Path):
    """Text from a .gz file, or from the same file already decompressed (some web servers unzip on the way)."""
    raw = Path(path).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return io.StringIO(raw.decode("utf-8"))


def cranfield(root: Path = DATA) -> dict:
    """1,400 aeronautics abstracts and 225 queries (Cleverdon, Cranfield 2, 1967).

    Queries are numbered 1–225 in the relevance file but carry their original, gappy numbers in cran.qry, so they
    are renumbered by position. Relevance codes 1 (complete answer) to 4 (minimum interest) become gains 4 to 1.
    Each query also has one pair coded −1: the paper whose author wrote that question. It is not a judgement of
    relevance and is left out.
    """
    text = _open(root / "cranfield.txt.gz").read()
    ids, titles, texts = [], [], []
    for block in re.split(r"^\.I ", text, flags=re.M)[1:]:
        did = block.split()[0]
        title = block.split(".T", 1)[1].split(".A", 1)[0] if ".T" in block else ""
        body = block.split(".W", 1)[1] if ".W" in block else ""
        ids.append(did)
        titles.append(" ".join(title.split()).rstrip(" ."))
        texts.append(" ".join(body.split()))
    qtext = _open(root / "cranfield_queries.txt.gz").read()
    queries = {}
    for k, block in enumerate(re.split(r"^\.I ", qtext, flags=re.M)[1:], start=1):
        queries[str(k)] = " ".join(block.split(".W", 1)[1].split())
    qrels: dict[str, dict[str, int]] = {}
    for line in _open(root / "cranfield_qrels.txt.gz"):
        q, d, code = line.split()
        code = int(code)
        if 1 <= code <= 4:
            qrels.setdefault(q, {})[d] = 5 - code
    return {"name": "cranfield", "ids": ids, "titles": titles, "texts": texts, "queries": queries, "qrels": qrels}


def scifact(root: Path = DATA) -> dict:
    """5,183 abstracts and scientific claims to verify (Wadden et al. 2020, as packaged by BEIR). Relevance is
    binary. The 300 test claims are the evaluation set, the 809 train claims are for tuning."""
    ids, titles, texts = [], [], []
    with _open(root / "scifact_corpus.jsonl.gz") as f:
        for line in f:
            d = json.loads(line)
            ids.append(d["_id"])
            titles.append(d["title"])
            texts.append(d["text"])
    queries = {}
    with _open(root / "scifact_queries.jsonl.gz") as f:
        for line in f:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]
    qrels, split = {}, {}
    for part in ("train", "test"):
        with _open(root / f"scifact_qrels_{part}.tsv.gz") as f:
            next(f)
            for line in f:
                q, d, s = line.split()
                qrels.setdefault(q, {})[d] = int(s)
                split[q] = part
    return {"name": "scifact", "ids": ids, "titles": titles, "texts": texts,
            "queries": {q: t for q, t in queries.items() if q in qrels}, "qrels": qrels, "split": split}


def sms(root: Path = DATA) -> tuple[list[str], list[int]]:
    """The SMS Spam Collection (Almeida, Gómez Hidalgo and Yamakami 2011): 5,574 messages, 747 spam."""
    msgs, labels = [], []
    for line in _open(root / "sms_spam.tsv.gz"):
        lab, msg = line.rstrip("\n").split("\t", 1)
        msgs.append(msg)
        labels.append(1 if lab == "spam" else 0)
    return msgs, labels


def documents(c: dict) -> list[str]:
    """The text to index. Cranfield abstracts already open with their title, so only SciFact adds it."""
    if c["name"] == "cranfield":
        return c["texts"]
    return [f"{t} {x}" for t, x in zip(c["titles"], c["texts"])]


def eval_queries(c: dict) -> list[str]:
    """Queries to report results on: SciFact's 300 test claims, all 225 Cranfield queries."""
    return [q for q in c["queries"] if c.get("split", {}).get(q, "test") == "test"]


def tune_queries(c: dict) -> list[str]:
    """Queries for choosing parameters: SciFact's train claims; for Cranfield, which has no split, the odd
    numbered queries (results on the even ones are then reported as held out)."""
    if c["name"] == "scifact":
        return [q for q in c["queries"] if c["split"][q] == "train"]
    return [q for q in c["queries"] if int(q) % 2 == 1]
