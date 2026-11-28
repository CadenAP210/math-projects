import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bridge():
    # loaded by path: other projects also have a package called `web`
    spec = importlib.util.spec_from_file_location("bridge06", ROOT / "web" / "bridge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exported_strategy_is_the_equilibrium(bridge):
    bridge._setup()
    s = bridge._S["solver"]
    eq = bridge._S["eq"]
    assert s.exploitability(eq) < 1e-5
    assert abs(s.value(eq) + 0.137319) < 1e-5


def test_hands_play_to_the_end_and_chips_balance(bridge):
    bridge.reset_stats()
    rng = np.random.default_rng(3)
    total = 0
    for h in range(60):
        st = json.loads(bridge.dispatch("new_hand", json.dumps({"human_seat": h % 2})))
        while not st["done"]:
            a = st["actions"][rng.integers(len(st["actions"]))]["code"]
            st = json.loads(bridge.dispatch("act", json.dumps({"action": a})))
        total += st["result"]
        # the pot is split between the players: what one wins the other loses
        assert abs(st["result"]) <= max(st["put"])
        if st["end"] == "showdown":
            m, me, ai = st["jack"], st["card"], st["ai_card"]
            assert np.sign(abs(ai - m) - abs(me - m)) * st["put"][0] == st["result"]
    stats = bridge._stats()
    assert stats["hands"] == 60 and stats["net"] == total
    assert stats["decisions"] > 60 and stats["mistake_cost"] > 0  # random play makes mistakes


def test_ai_explanations(bridge):
    for _ in range(40):
        st = bridge.new_hand(1)  # the AI acts first
        e = next(x for x in st["events"] if x["who"] == "ai")
        assert abs(sum(e["probs"]) - 1) < 1e-9 and abs(sum(e["belief"]) - 1) < 1e-9
        while not st["done"]:
            st = bridge.act(st["actions"][-1]["code"])


def test_spot_and_training(bridge):
    sp = bridge.spot("kk/k", 6)
    assert sp["names"] == ["check", "bet"] and len(sp["strategy"]) == 13
    assert "called_share" in sp
    r = bridge.train("cfr+", 50, restart=True)
    assert r["iterations"] == 50 and r["exploitability"] < 0.05
    json.loads(bridge.dispatch("style_report", "{}"))
