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


def test_pooled_rho_endpoints():
    prob = call("rho_problem", bits=24)
    jobs = [f"j{i}" for i in range(3)]
    # One bridge module stands in for three workers by running the jobs in turn.
    from ecc.attacks import RhoWalk  # noqa: F401
    table, k = {}, None
    walks = {}
    for i, job in enumerate(jobs):
        call("rho_start", job=job, bits=24, Q=prob["Q"], step_seed=prob["step_seed"], start_seed=i)
        walks[job] = bridge.WALKS.pop(job)
    while k is None:
        for job in jobs:
            bridge.WALKS[job] = walks[job]
            out = call("rho_run", job=job, ops=512)
            for x, y, a, b in out["dps"]:
                if (x, y) in table and table[(x, y)][1] != b:
                    k = call("rho_solve", bits=24, Q=prob["Q"], a0=table[(x, y)][0], b0=table[(x, y)][1], a1=a, b1=b)["k"]
                    if k:
                        break
                table[(x, y)] = (a, b)
            if k:
                break
    assert k == prob["k"]
