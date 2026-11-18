"""The web UI's Python entry points, tested in CPython before they run in Pyodide."""

import json
import math

import numpy as np
import pytest

from web import bridge


def call(name, **kwargs):
    return json.loads(bridge.dispatch(name, json.dumps(kwargs)))


def test_analyze_graph_values_and_gradients():
    out = call("analyze", expr="tanh(x*y) + exp(x)", values={"x": 0.5, "y": 2.0})
    assert "error" not in out
    by_label = {n["label"]: n for n in out["nodes"]}
    assert by_label["x"]["kind"] == "input"
    assert by_label["tanh"]["value"] == pytest.approx(math.tanh(1.0))
    output = out["nodes"][out["output"]]
    assert output["value"] == pytest.approx(math.tanh(1.0) + math.exp(0.5))
    assert output["grad"] == pytest.approx(1.0)

    grads = {v["name"]: v for v in out["variables"]}
    sech2 = 1 - math.tanh(1.0) ** 2
    assert grads["x"]["grad"] == pytest.approx(2.0 * sech2 + math.exp(0.5))
    assert grads["y"]["grad"] == pytest.approx(0.5 * sech2)
    assert grads["x"]["fd"] == pytest.approx(grads["x"]["grad"], abs=1e-8)
    assert [v["name"] for v in out["variables"]] == ["x", "y"]


def test_parents_come_before_children():
    out = call("analyze", expr="log(x*x + y*y) * z", values={"x": 1.0, "y": 2.0, "z": 3.0})
    for i, node in enumerate(out["nodes"]):
        assert all(p < i for p in node["parents"])


def test_hessian_of_cubic():
    # f = x³ − 3xy², so H = [[6x, −6y], [−6y, −6x]]
    out = call("analyze", expr="x^3 - 3*x*y^2", values={"x": 1.5, "y": -0.5})
    np.testing.assert_allclose(out["hessian"]["rows"], [[9.0, 3.0], [3.0, -9.0]])


@pytest.mark.parametrize(
    "expr,fragment",
    [
        ("", "Type a function"),
        ("x +", "complete expression"),
        ("__import__('os')", "isn't allowed"),
        ("x.data", "isn't allowed"),
        ("sin(x)", "Unknown name"),
        ("2 + 3", "at least one of x, y or z"),
        ("log(x)", "isn't finite"),
        ("x^y", "Exponents must be numbers"),
        ("exp(x, y)", "one argument"),
    ],
)
def test_analyze_reports_readable_errors(expr, fragment):
    out = call("analyze", expr=expr, values={"x": -1.0, "y": 2.0, "z": 0.0})
    assert fragment in out["error"]


def test_playground_trains_and_reports_state():
    start = call("playground_reset", dataset="moons", hidden=16, optimizer="adam", lr=0.03)
    assert len(start["points"]) == len(start["labels"]) > 0
    assert len(start["grid"]) == start["grid_size"] ** 2
    state = start
    for _ in range(10):
        state = call("playground_step", steps=30, sharpness=False)
    assert state["step"] == 300
    assert state["loss"] < start["loss"]
    assert state["accuracy"] > 0.95
    assert call("playground_step", steps=1, sharpness=True)["sharpness"] > 0


def test_playground_reports_divergence_as_null():
    call("playground_reset", dataset="spiral", hidden=8, optimizer="sgd", lr=1e6)
    state = call("playground_step", steps=20, sharpness=True)
    assert state["loss"] is None or math.isfinite(state["loss"])


def test_digits_predict_returns_probabilities_and_saliency():
    out = call("digits_predict", pixels=[0.0] * 784)
    assert len(out["probs"]) == 10
    assert sum(out["probs"]) == pytest.approx(1.0, abs=1e-3)
    assert len(out["saliency"]) == 784
    assert 0 <= out["top"] <= 9
