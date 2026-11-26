"""Build data/graphs.npz from four public networks.

    python3 scripts/prepare_data.py FOLDER

FOLDER holds the downloads (see data/ATTRIBUTION.md):
    email/email-Eu-core.txt, email/labels.txt                       SNAP email-Eu-core and its departments
    polblogs/polblogs.gml                                           Adamic and Glance's political blogs
    wiki/wikispeedia_paths-and-graph/{articles,links,categories}.tsv  SNAP Wikispeedia
The karate club comes from networkx, which is used here only to load it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def karate():
    g = nx.karate_club_graph()
    edges = np.array(sorted(g.edges()), dtype=np.int32)
    labels = np.array([0 if g.nodes[i]["club"] == "Mr. Hi" else 1 for i in range(34)], dtype=np.int32)
    return {"n": 34, "src": edges[:, 0], "dst": edges[:, 1], "labels": labels,
            "label_names": np.array(["Mr. Hi", "Officer"])}


def email(folder: Path):
    e = np.loadtxt(folder / "email" / "email-Eu-core.txt", dtype=np.int32)
    lab = np.loadtxt(folder / "email" / "labels.txt", dtype=np.int32)
    labels = np.zeros(lab[:, 0].max() + 1, np.int32)
    labels[lab[:, 0]] = lab[:, 1]
    return {"n": len(labels), "src": e[:, 0], "dst": e[:, 1], "labels": labels}


def polblogs(folder: Path):
    # The GML file repeats some edges, which networkx's reader rejects, so it is parsed here directly.
    text = (folder / "polblogs" / "polblogs.gml").read_text()
    nodes = re.findall(r'node \[\s*id (\d+)\s*label "([^"]*)"\s*value (\d)', text)
    index = {int(i): k for k, (i, _, _) in enumerate(nodes)}
    pairs = re.findall(r"edge \[\s*source (\d+)\s*target (\d+)", text)
    edges = np.array([(index[int(a)], index[int(b)]) for a, b in pairs], dtype=np.int32)
    return {"n": len(nodes), "src": edges[:, 0], "dst": edges[:, 1],
            "labels": np.array([int(v) for _, _, v in nodes], dtype=np.int32),
            "names": np.array([name for _, name, _ in nodes]), "label_names": np.array(["liberal", "conservative"])}


def wiki(folder: Path):
    base = folder / "wiki" / "wikispeedia_paths-and-graph"
    rows = lambda f: [line.rstrip("\n").split("\t") for line in open(base / f, encoding="utf-8")
                      if line.strip() and not line.startswith("#")]
    names = [r[0] for r in rows("articles.tsv")]
    index = {v: i for i, v in enumerate(names)}
    edges = np.array([(index[a], index[b]) for a, b in rows("links.tsv")], dtype=np.int32)
    # The first category listed for an article, at its top level ("subject.Science.Biology" -> "Science").
    first = {}
    for a, c in rows("categories.tsv"):
        first.setdefault(a, c.split(".")[1])
    subjects = sorted(set(first.values()))
    labels = np.array([subjects.index(first[a]) if a in first else -1 for a in names], dtype=np.int32)
    return {"n": len(names), "src": edges[:, 0], "dst": edges[:, 1], "labels": labels,
            "names": np.array([unquote(a).replace("_", " ") for a in names]), "label_names": np.array(subjects)}


def main(folder: Path):
    out = {}
    for name, d in [("karate", karate()), ("email", email(folder)), ("polblogs", polblogs(folder)), ("wiki", wiki(folder))]:
        for k, v in d.items():
            out[f"{name}_{k}"] = np.asarray(v)
        print(f"{name}: {d['n']} nodes, {len(d['src'])} edges")
    np.savez_compressed(ROOT / "data" / "graphs.npz", **out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
