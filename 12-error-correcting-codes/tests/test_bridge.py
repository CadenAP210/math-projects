import json

from web import bridge


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def test_make_and_inspect_round_trip_with_damage():
    sym = call("make", text="https://example.org", level="Q")
    rows = [list(r) for r in sym["rows"]]
    for r in range(10, 14):  # scuff a small patch of data
        for c in range(10, 14):
            rows[r][c] = "1"
    out = call("inspect", rows=["".join(r) for r in rows])
    assert out["ok"] and out["text"] == "https://example.org"
    assert sum(len(b["errors"]) for b in out["blocks"]) > 0
    assert all(len(cell) == 8 for b in out["blocks"] for cell in b["cells"])


def test_inspect_reports_failed_blocks_instead_of_raising():
    sym = call("make", text="hello", level="L")
    # Ink over the whole bottom-right data area: far more than seven check symbols can repair.
    rows = [r[:9] + "1" * (len(r) - 9) if i >= 9 else r for i, r in enumerate(sym["rows"])]
    out = call("inspect", rows=rows)
    assert not out["ok"] and "blocks" in out["problem"]


def test_photo_then_read():
    sym = call("make", text="photo test", level="M")
    ink = [[float(c) for c in row] for row in sym["rows"]]
    shot = call("photo", ink=ink, angle=20, tilt=0.15, light=0.3, blur=1.0, noise=5, seed=1)
    out = call("read_photo", pixels=shot["pixels"], w=shot["w"], h=shot["h"])
    assert out["ok"] and out["text"] == "photo test"


def test_rs_trace_shows_each_step():
    word = call("rs_trace", message="HELLO", nsym=6, received=[0] * 11, erasures=[])["codeword"]
    bad = list(word)
    bad[1] ^= 0x55
    bad[7] ^= 0x0F
    out = call("rs_trace", message="HELLO", nsym=6, received=bad, erasures=[3])
    assert out["ok"] and out["message"] == "HELLO" and out["matches"]
    assert out["positions"] == [1, 3, 7] and out["errors"] == [1, 7] and out["erasures"] == [3]
    assert len(out["locator"]) == 4  # degree 3: one root per position


def test_transmit_all_schemes():
    bits = "".join("1" if (i * 7) % 5 < 2 else "0" for i in range(1500))
    for scheme in ("uncoded", "ldpc", "polar"):
        out = call("transmit", bits=bits, scheme=scheme, ebn0=4.0, seed=1)
        assert len(out["bits"]) == 1500
        if scheme != "uncoded":
            assert out["errors"] == 0 and out["flipped"] > 0
    assert call("transmit", bits=bits, scheme="uncoded", ebn0=0.0, seed=1)["errors"] > 50


def test_ber_point():
    out = call("ber_point", scheme="polar", ebn0=2.0, frames=20, seed=3)
    assert out["bits"] == 20 * 512 and 0 <= out["errors"] <= out["bits"]
