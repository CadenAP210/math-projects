import re
import shutil
import subprocess
import zlib

import numpy as np
import pytest

from scanner import pdf


def _objects(data: bytes):
    return {int(m.group(1)): m.start() for m in re.finditer(rb"(\d+) 0 obj", data)}


def test_xref_offsets_point_at_objects():
    bw = np.where(np.random.default_rng(0).random((40, 30)) > 0.5, 255.0, 0.0)
    data = pdf.write_pdf([bw, np.full((20, 10, 3), 128.0)])
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    start = int(data[data.rindex(b"startxref") + 10 :].split()[0])
    lines = data[start:].split(b"\n")
    n = int(lines[1].split()[1])
    offsets = [int(l[:10]) for l in lines[3 : 3 + n - 1]]
    objs = _objects(data)
    assert offsets == [objs[i] for i in range(1, n)]


def test_one_bit_page_round_trips():
    rng = np.random.default_rng(1)
    bw = np.where(rng.random((33, 21)) > 0.5, 255.0, 0.0)
    data = pdf.write_pdf([bw])
    m = re.search(rb"/BitsPerComponent 1 /Filter /FlateDecode /Length (\d+) >>\nstream\n", data)
    raw = zlib.decompress(data[m.end() : m.end() + int(m.group(1))])
    bits = np.unpackbits(np.frombuffer(raw, np.uint8).reshape(33, -1), axis=1)[:, :21]
    assert np.array_equal(bits.astype(bool), bw > 127)


def test_page_size_follows_dpi():
    data = pdf.write_pdf([np.zeros((1650, 1275))], dpi=150)
    assert b"/MediaBox [0 0 612.00 792.00]" in data  # US letter


@pytest.mark.skipif(shutil.which("pdfimages") is None, reason="poppler not installed")
def test_poppler_reads_it(tmp_path):
    f = tmp_path / "t.pdf"
    f.write_bytes(pdf.write_pdf([np.where(np.eye(50) > 0, 0.0, 255.0), np.zeros((10, 10, 3)), np.full((8, 8), 100.0)]))
    out = subprocess.run(["pdfimages", "-list", str(f)], capture_output=True, text=True, check=True).stdout
    rows = [l.split() for l in out.splitlines()[2:]]
    assert [(r[5], r[7]) for r in rows] == [("gray", "1"), ("rgb", "8"), ("gray", "8")]
