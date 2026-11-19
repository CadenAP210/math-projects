import json

from web import bridge


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def test_sign_and_verify_both_schemes():
    for curve, scheme in (("P-256", "ecdsa"), ("secp256k1", "ecdsa"), ("secp256k1", "schnorr")):
        key = call("keygen", curve=curve)
        out = call("sign", curve=curve, d=key["d"], message="hello", scheme=scheme)
        assert out["valid"]
        sig = out["der"] if scheme == "ecdsa" else out["sig"]
        assert call("verify", curve=curve, pub=out["pub"], message="hello", scheme=scheme, sig=sig)["valid"]
        assert not call("verify", curve=curve, pub=out["pub"], message="hellO", scheme=scheme, sig=sig)["valid"]


def test_attack_endpoint():
    for method in ("rho", "bsgs"):
        out = call("attack", bits=20, method=method)
        assert out["ok"] and out["found"] == out["k"]


def test_nonce_reuse_endpoint():
    key = call("keygen", curve="secp256k1")
    bad = call("nonce_reuse", curve="secp256k1", d=key["d"], first="a", second="b", reuse=True)
    assert bad["same_r"] and bad["recovered"]["matches"] and bad["recovered"]["d"] == key["d"]
    good = call("nonce_reuse", curve="secp256k1", d=key["d"], first="a", second="b", reuse=False)
    assert not good["same_r"] and "recovered" not in good


def test_info_lists_toy_curves():
    assert [t["bits"] for t in call("info")["toys"]] == list(range(16, 41, 2))
