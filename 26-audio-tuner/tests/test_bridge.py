"""The page's endpoints, called the way the worker calls them."""

import base64
import json

import numpy as np

from web import bridge

RATE = 48000


def call(fn, **kw):
    return json.loads(bridge.dispatch(fn, json.dumps(kw)))


def enc(x):
    return base64.b64encode(np.asarray(x, "<f4").tobytes()).decode()


def dec(s):
    return np.frombuffer(base64.b64decode(s), "<f4")


def test_tone_then_pitch_every_method():
    t = call("tone", midi=45, rate=RATE, detune=12.0)
    x = dec(t["audio"])
    frame = enc(x[4800:4800 + 2048])
    for method in ("yin", "autocorrelation", "unbiased", "fft"):
        r = call("pitch", samples=frame, rate=RATE, method=method)
        assert r["name"] == "A2" and "curve" in r
    r = call("pitch", samples=frame, rate=RATE, method="yin")
    assert abs(r["cents"] - 12.0) < 2.5  # 12 cents sharp, plus the string's own stiffness
    assert call("pitch", samples=enc(np.zeros(2048)), rate=RATE)["freq"] is None
    g = call("guitar_check", readings=[110.0, 110.2, 109.9, 220.0, 110.1])
    assert g["name"] == "A2" and g["n"] == 4


def test_design_and_measure_round_trip():
    bands = [{"kind": "peaking", "freq": 1000.0, "gain": 6.0, "q": 1.0}, {"kind": "highpass", "freq": 80.0, "q": 0.7071}]
    d = call("design", bands=bands, rate=RATE)
    assert len(d["bands"]) == 2 and all(s["stable"] for s in d["sections"])
    from tunefx import effects as E

    x = np.random.default_rng(0).standard_normal(RATE * 3).astype("<f4") * 0.25
    y = E.equalize(x.astype(float), bands, RATE)
    m = call("measure", x=enc(x), y=enc(y), rate=RATE, bands=bands)
    assert m["max_err"] < 0.15 and m["coherence"] > 0.99


def test_pedalboard_and_correction():
    riff = call("riff", rate=RATE)["audio"]
    ir = call("room", rate=RATE, rt60=0.6)
    assert 0.4 < ir["rt60"] < 0.8
    out = call("render", audio=riff, rate=RATE, eq=[{"kind": "peaking", "freq": 800.0, "gain": 3.0, "q": 1.0}],
               echo={"delay": 0.3, "feedback": 0.4, "damping": 3000.0, "mix": 0.5}, reverb={"mix": 0.3})
    y = dec(out["audio"])
    assert len(y) > len(dec(riff)) and np.max(np.abs(y)) <= 0.99
    e = call("echo_info", rate=RATE, delay=0.3, feedback=0.4, damping=3000.0)
    assert e["radius"] < 1
    voice = call("singer", rate=RATE)["audio"]
    c = call("correct", audio=voice, rate=RATE, key="C", scale="major")
    assert c["before"] > 20 and c["after"] < 6
    live = call("live_start", rate=RATE)
    v = dec(voice)
    for i in range(0, 20 * live["hop"], live["hop"]):
        r = call("live_push", block=enc(v[i:i + live["hop"]]))
    assert len(dec(r["audio"])) == live["hop"]
