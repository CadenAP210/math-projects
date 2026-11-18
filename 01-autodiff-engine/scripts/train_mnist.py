"""Train an MLP on MNIST with only the autodiff engine, tracking the top Hessian eigenvalue.

Run from the project root:  python3 scripts/train_mnist.py
Writes results/train_log.json and results/mnist_training.png.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from autodiff import Tensor, no_grad  # noqa: E402
from autodiff.hessian import top_hessian_eigenvalue  # noqa: E402
from autodiff.nn import MLP, Linear, cross_entropy  # noqa: E402
from autodiff.optim import Adam  # noqa: E402
from mnist import load_mnist  # noqa: E402

RESULTS = ROOT / "results"


def accuracy(model, x, y, batch=2000) -> float:
    correct = 0
    with no_grad():
        for i in range(0, len(x), batch):
            correct += int((model(Tensor(x[i : i + batch])).data.argmax(axis=1) == y[i : i + batch]).sum())
    return correct / len(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    parser.add_argument("--hessian-every", type=int, default=200, help="steps between eigenvalue estimates")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    x_train, y_train, x_test, y_test = load_mnist()
    model = MLP([784, *args.hidden, 10], rng=rng, dtype=np.float32)
    params = model.parameters()
    opt = Adam(params, lr=args.lr)

    # A fixed batch gives eigenvalue estimates that are comparable across training.
    probe = rng.choice(len(x_train), size=1000, replace=False)
    x_probe, y_probe = Tensor(x_train[probe]), y_train[probe]

    log = {"config": vars(args), "steps": [], "loss": [], "epochs": [], "hessian": []}
    step = 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(x_train))
        for i in range(0, len(order), args.batch_size):
            idx = order[i : i + args.batch_size]
            loss = cross_entropy(model(Tensor(x_train[idx])), y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

            log["steps"].append(step)
            log["loss"].append(loss.item())
            if step % args.hessian_every == 0:
                lam = top_hessian_eigenvalue(lambda: cross_entropy(model(x_probe), y_probe), params, iters=20, seed=step)
                log["hessian"].append({"step": step, "eigenvalue": lam})
            step += 1

        train_acc = accuracy(model, x_train, y_train)
        test_acc = accuracy(model, x_test, y_test)
        log["epochs"].append({"epoch": epoch, "step": step, "train_acc": train_acc, "test_acc": test_acc})
        print(
            f"epoch {epoch}: loss {np.mean(log['loss'][-100:]):.4f}  "
            f"train {train_acc:.4f}  test {test_acc:.4f}  "
            f"λ_max {log['hessian'][-1]['eigenvalue']:.2f}  ({time.time() - start:.0f}s)"
        )

    log["seconds"] = time.time() - start
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "train_log.json").write_text(json.dumps(log, indent=1))
    # The web demo loads these weights to classify digits drawn in the browser.
    linears = [layer for layer in model.layers if isinstance(layer, Linear)]
    np.savez(
        RESULTS / "mnist_mlp.npz",
        **{f"w{i}": layer.weight.data for i, layer in enumerate(linears)},
        **{f"b{i}": layer.bias.data for i, layer in enumerate(linears)},
    )
    plot(log)


def plot(log: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    loss = np.array(log["loss"])
    window = 50
    smooth = np.convolve(loss, np.ones(window) / window, mode="valid")
    ax1.plot(log["steps"], loss, color="0.8", linewidth=0.5, label="per batch")
    ax1.plot(log["steps"][window - 1 :], smooth, color="C0", label=f"{window}-step mean")
    ax1.set_yscale("log")
    ax1.set_xlabel("step")
    ax1.set_ylabel("cross-entropy loss")
    final = log["epochs"][-1]
    ax1.set_title(f"MNIST training loss (test accuracy {final['test_acc']:.2%})")
    ax1.legend()

    h = log["hessian"]
    ax2.plot([p["step"] for p in h], [p["eigenvalue"] for p in h], marker="o", color="C1")
    ax2.set_xlabel("step")
    ax2.set_ylabel("largest Hessian eigenvalue")
    ax2.set_title("Sharpness via power iteration on H·v")

    fig.tight_layout()
    fig.savefig(RESULTS / "mnist_training.png", dpi=150)


if __name__ == "__main__":
    main()
