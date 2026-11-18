"""Entry points for the web UI.

The page's Pyodide worker calls ``dispatch(name, json_args)`` and gets a JSON
string back. Everything here is thin glue: the numbers come from the
``autodiff`` package, the same code the tests and the MNIST run use.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from autodiff import Tensor, grad, no_grad
from autodiff.hessian import top_hessian_eigenvalue
from autodiff.nn import MLP, Linear, cross_entropy
from autodiff.optim import SGD, Adam
from autodiff.tensor import _topological_order

WEIGHTS = Path(__file__).resolve().parent.parent / "results" / "mnist_mlp.npz"

API = {}


def endpoint(fn):
    API[fn.__name__] = fn
    return fn


def dispatch(name: str, args_json: str) -> str:
    return json.dumps(API[name](**json.loads(args_json)), allow_nan=False)


def _num(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def _fmt(value: float) -> str:
    return f"{value:.4g}"


# ----- expression graph ------------------------------------------------------

VARIABLES = ("x", "y", "z")


def _const(value) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(np.float64(value))


FUNCTIONS = {
    "exp": lambda t: _const(t).exp(),
    "log": lambda t: _const(t).log(),
    "tanh": lambda t: _const(t).tanh(),
    "relu": lambda t: _const(t).relu(),
}

# Whitelist tokenizer: anything outside numbers, the names above and arithmetic is
# rejected before eval, so expressions cannot reach attributes or builtins.
_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)|(?P<name>[A-Za-z][A-Za-z0-9]*)|(?P<op>\*\*|[-+*/^(),]))"
)
_OP_LABELS = {"+": "+", "*": "×", "exp": "exp", "log": "log", "tanh": "tanh", "relu": "relu"}


class ExpressionError(ValueError):
    pass


def _compile(expr: str):
    expr = expr.strip()
    if not expr:
        raise ExpressionError("Type a function, for example tanh(x*y).")
    if len(expr) > 200:
        raise ExpressionError("Keep the function under 200 characters.")
    used: set[str] = set()
    pos = 0
    while pos < len(expr):
        match = _TOKEN.match(expr, pos)
        if match is None or match.end() == pos:
            bad = expr[pos:].lstrip()[:1]
            raise ExpressionError(
                f"“{bad}” isn't allowed. Use numbers, x, y, z, + − * / ^ and exp, log, tanh, relu."
            )
        name = match.group("name")
        if name is not None:
            if name not in VARIABLES and name not in FUNCTIONS:
                raise ExpressionError(f"Unknown name “{name}”. Use x, y, z, exp, log, tanh or relu.")
            if name in VARIABLES:
                used.add(name)
        pos = match.end()
    try:
        code = compile(expr.replace("^", "**"), "<f>", "eval")
    except SyntaxError:
        raise ExpressionError("That isn't a complete expression. Check for a missing number or parenthesis.")
    return code, used


def _evaluate(code, values: dict, track: bool):
    inputs = {n: Tensor(np.float64(values.get(n, 0.0)), requires_grad=track) for n in VARIABLES}
    try:
        with np.errstate(all="ignore"):
            out = eval(code, {"__builtins__": {}}, {**inputs, **FUNCTIONS})
    except TypeError as err:
        if "constant exponents" in str(err):
            raise ExpressionError("Exponents must be numbers, as in x^2. For a variable exponent write exp(y*log(x)).")
        raise ExpressionError("exp, log, tanh and relu each take one argument.")
    except (ZeroDivisionError, OverflowError):
        raise ExpressionError("The constant part of the expression divides by zero or overflows.")
    return _const(out), inputs


@endpoint
def analyze(expr: str, values: dict) -> dict:
    try:
        code, used = _compile(expr)
        if not used:
            raise ExpressionError("Use at least one of x, y or z so there is something to differentiate.")
        out, inputs = _evaluate(code, values, track=True)
        if not np.isfinite(out.data):
            raise ExpressionError(
                "f isn't finite at these values. log needs a positive input and division a nonzero denominator."
            )
    except ExpressionError as err:
        return {"error": str(err)}

    order = _topological_order(out)
    index = {id(node): i for i, node in enumerate(order)}
    names = {id(t): n for n, t in inputs.items()}
    adjoints = grad(out, order)

    nodes = []
    for node, adjoint in zip(order, adjoints):
        if id(node) in names:
            kind, label = "input", names[id(node)]
        elif node._backward is None:
            kind, label = "const", _fmt(float(node.data))
        elif node._op.startswith("**"):
            kind, label = "op", "^" + _fmt(float(node._op[2:]))
        else:
            kind, label = "op", _OP_LABELS.get(node._op, node._op)
        nodes.append(
            {
                "label": label,
                "kind": kind,
                "value": _num(node.data),
                "grad": _num(adjoint.data) if node.requires_grad else None,
                "parents": [index[id(p)] for p in node._parents],
            }
        )

    variables = [inputs[n] for n in VARIABLES if n in used]
    var_names = [n for n in VARIABLES if n in used]
    first = grad(out, variables, create_graph=True)
    hessian = []
    for g in first:
        row = grad(g, variables) if g.requires_grad else [Tensor(0.0)] * len(variables)
        hessian.append([_num(h.data) for h in row])

    h = 1e-6
    report = []
    for name, g in zip(var_names, first):
        report.append(
            {
                "name": name,
                "value": float(values.get(name, 0.0)),
                "grad": _num(g.data),
                "fd": _finite_difference(code, values, name, h),
            }
        )

    return {
        "nodes": nodes,
        "output": index[id(out)],
        "variables": report,
        "hessian": {"names": var_names, "rows": hessian},
    }


def _finite_difference(code, values: dict, name: str, h: float) -> float | None:
    def f(offset):
        shifted = {**values, name: float(values.get(name, 0.0)) + offset}
        with no_grad():
            out, _ = _evaluate(code, shifted, track=False)
        return float(out.data)

    return _num((f(h) - f(-h)) / (2 * h))


# ----- training playground ---------------------------------------------------

GRID = 64
EXTENT = 1.5
_play: dict = {}


def _dataset(name: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    half = n // 2
    if name == "spiral":
        r = np.linspace(0.12, 1.0, half)
        t = 3.0 * np.pi * r
        arm = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
        x = np.concatenate([arm, -arm]) * 1.2 + rng.normal(0, 0.03, (2 * half, 2))
    elif name == "moons":
        t = rng.uniform(0, np.pi, half)
        upper = np.stack([np.cos(t), np.sin(t)], axis=1)
        lower = np.stack([1 - np.cos(t), 0.5 - np.sin(t)], axis=1)
        x = (np.concatenate([upper, lower]) - [0.5, 0.25]) * 0.8 + rng.normal(0, 0.06, (2 * half, 2))
    elif name == "circles":
        t = rng.uniform(0, 2 * np.pi, 2 * half)
        r = np.concatenate([np.full(half, 0.45), np.full(half, 1.05)]) + rng.normal(0, 0.06, 2 * half)
        x = np.stack([r * np.cos(t), r * np.sin(t)], axis=1)
    elif name == "xor":
        x = rng.uniform(-1.1, 1.1, (2 * half, 2))
        x += 0.1 * np.sign(x)
        labels = (x[:, 0] * x[:, 1] > 0).astype(np.int64)
        return x, labels
    else:
        raise ValueError(f"unknown dataset {name}")
    return x, np.repeat([0, 1], half)


def _play_state(sharpness: bool) -> dict:
    model, x, y = _play["model"], _play["x"], _play["y"]
    xs = np.linspace(-EXTENT, EXTENT, GRID)
    mesh = np.stack(np.meshgrid(xs, xs[::-1]), axis=-1).reshape(-1, 2)  # rows run top to bottom
    with no_grad(), np.errstate(all="ignore"):
        logits = model(Tensor(x)).data
        loss = cross_entropy(model(Tensor(x)), y).item()
        grid_logits = model(Tensor(mesh)).data
    margin = np.clip(grid_logits[:, 1] - grid_logits[:, 0], -50, 50)
    prob = np.nan_to_num(1 / (1 + np.exp(-margin)), nan=0.5)
    state = {
        "step": _play["step"],
        "loss": _num(loss),
        "accuracy": float((logits.argmax(axis=1) == y).mean()),
        "grid": np.round(prob, 3).tolist(),
        "grid_size": GRID,
        "extent": EXTENT,
    }
    if sharpness and state["loss"] is not None:
        with np.errstate(all="ignore"):
            lam = top_hessian_eigenvalue(
                lambda: cross_entropy(model(Tensor(x)), y), _play["params"], iters=10, seed=_play["step"]
            )
        state["sharpness"] = _num(lam)
    return state


@endpoint
def playground_reset(dataset: str, hidden: int, optimizer: str, lr: float, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x, y = _dataset(dataset, 240, rng)
    model = MLP([2, int(hidden), int(hidden), 2], rng=rng)
    params = model.parameters()
    opt = Adam(params, lr=lr) if optimizer == "adam" else SGD(params, lr=lr, momentum=0.9)
    _play.update(model=model, params=params, opt=opt, x=x, y=y, step=0)
    return {"points": np.round(x, 4).tolist(), "labels": y.tolist(), **_play_state(sharpness=True)}


@endpoint
def playground_step(steps: int, sharpness: bool) -> dict:
    model, opt, x, y = _play["model"], _play["opt"], Tensor(_play["x"]), _play["y"]
    with np.errstate(all="ignore"):
        for _ in range(int(steps)):
            loss = cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            _play["step"] += 1
    return _play_state(sharpness)


# ----- digit reader ----------------------------------------------------------

_digits: dict = {}


def _digit_model() -> MLP:
    if "model" not in _digits:
        data = np.load(WEIGHTS)
        count = len([k for k in data.files if k.startswith("w")])
        weights = [data[f"w{i}"] for i in range(count)]
        biases = [data[f"b{i}"] for i in range(count)]
        sizes = [weights[0].shape[0]] + [w.shape[1] for w in weights]
        model = MLP(sizes, dtype=np.float32)
        for layer, w, b in zip([m for m in model.layers if isinstance(m, Linear)], weights, biases):
            layer.weight.data, layer.bias.data = w, b
        _digits["model"] = model
    return _digits["model"]


@endpoint
def digits_predict(pixels: list[float]) -> dict:
    model = _digit_model()
    x = Tensor(np.asarray(pixels, dtype=np.float32).reshape(1, 784), requires_grad=True)
    logits = model(x)
    z = logits.data[0].astype(np.float64)
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    top = int(probs.argmax())
    # Saliency: ∂(winning logit)/∂(pixel), from the same backward pass used in training.
    pick = np.zeros((1, 10), dtype=np.float32)
    pick[0, top] = 1.0
    (saliency,) = grad((logits * Tensor(pick)).sum(), [x])
    return {
        "probs": np.round(probs, 4).tolist(),
        "top": top,
        "saliency": np.round(saliency.data.reshape(-1).astype(np.float64), 5).tolist(),
    }
