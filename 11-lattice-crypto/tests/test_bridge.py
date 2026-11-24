import json

from web import bridge


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def test_reduce2d_ends_reduced_and_keeps_the_determinant():
    r = call("reduce2d", basis=[[47, 15], [61, 20]])
    first, last = r["steps"][0], r["steps"][-1]
    assert last["lovasz"] and last["size"]
    assert first["det"] == last["det"] == abs(47 * 20 - 15 * 61)
    assert len(r["steps"]) > 2


def test_reduce2d_rejects_collinear_vectors():
    assert "error" in call("reduce2d", basis=[[2, 4], [3, 6]])


def test_scramble_keeps_the_lattice():
    r = call("scramble", basis=[[5, 1], [-1, 4]], seed=3)
    assert r["det"] == 21


def test_regev_round_trip_and_noise_breaks_it():
    ok = call("regev", text="hi", sigma=3)
    assert ok["text"] == "hi" and ok["wrong"] == 0
    bad = call("regev", text="the noise is too big now", sigma=120)
    assert bad["wrong"] > 0


def test_attack_small_dimension():
    r = call("attack", n=10, seed=1)
    assert r["success"] and r["recovered"] == r["secret"]
    assert len(r["after"]) == r["dimension"]


def test_kem_flow_and_tampering():
    k = call("kem_keygen", set_name="ML-KEM-768")
    assert k["ek_bytes"] == 1184
    e = call("kem_encaps")
    d = call("kem_decaps")
    assert d["match"] and d["key"] == e["key"]
    assert max(abs(x) for x in d["noise"]) < 3329 / 4
    t = call("kem_decaps", flip=100)
    assert not t["match"]
