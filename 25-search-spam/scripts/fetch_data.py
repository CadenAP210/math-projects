"""Download the datasets and repack them, gzipped, into data/ (raw downloads go to data/raw/, which git ignores).

  Cranfield 1400 (Glasgow IR group's copy)      → data/cranfield.txt.gz, cranfield_queries.txt.gz, cranfield_qrels.txt.gz
  SciFact, BEIR packaging                       → data/scifact_corpus.jsonl.gz, scifact_queries.jsonl.gz, scifact_qrels_{train,test}.tsv.gz
  UCI SMS Spam Collection                       → data/sms_spam.tsv.gz
  Porter's stemmer test vocabulary              → tests/porter_voc.txt.gz, tests/porter_output.txt.gz

    python3 scripts/fetch_data.py
"""

from __future__ import annotations

import gzip
import subprocess
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, RAW, TESTS = ROOT / "data", ROOT / "data" / "raw", ROOT / "tests"
SOURCES = {
    "cran.tar.gz": "http://ir.dcs.gla.ac.uk/resources/test_collections/cran/cran.tar.gz",
    "scifact.zip": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "sms+spam+collection.zip": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "voc.txt": "https://tartarus.org/martin/PorterStemmer/voc.txt",
    "output.txt": "https://tartarus.org/martin/PorterStemmer/output.txt",
}


def fetch() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (RAW / name).exists():
            print("downloading", url)
            subprocess.run(["curl", "-sSfL", "--max-time", "300", "-o", str(RAW / name), url], check=True)


def gz(dest: Path, data: bytes) -> None:
    with gzip.GzipFile(dest, "wb", mtime=0) as f:
        f.write(data)


def repack() -> None:
    with tarfile.open(RAW / "cran.tar.gz") as t:
        for member, out in (("cran.all.1400", "cranfield.txt.gz"), ("cran.qry", "cranfield_queries.txt.gz"),
                            ("cranqrel", "cranfield_qrels.txt.gz")):
            gz(DATA / out, t.extractfile(member).read())
    with zipfile.ZipFile(RAW / "scifact.zip") as z:
        for member, out in (("scifact/corpus.jsonl", "scifact_corpus.jsonl.gz"),
                            ("scifact/queries.jsonl", "scifact_queries.jsonl.gz"),
                            ("scifact/qrels/train.tsv", "scifact_qrels_train.tsv.gz"),
                            ("scifact/qrels/test.tsv", "scifact_qrels_test.tsv.gz")):
            gz(DATA / out, z.read(member))
    with zipfile.ZipFile(RAW / "sms+spam+collection.zip") as z:
        gz(DATA / "sms_spam.tsv.gz", z.read("SMSSpamCollection"))
    gz(TESTS / "porter_voc.txt.gz", (RAW / "voc.txt").read_bytes())
    gz(TESTS / "porter_output.txt.gz", (RAW / "output.txt").read_bytes())


if __name__ == "__main__":
    fetch()
    repack()
    for p in sorted(DATA.glob("*.gz")):
        print(f"{p.name:32s} {p.stat().st_size:>10,} bytes")
