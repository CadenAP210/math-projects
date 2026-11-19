# Autodiff and Neural Network Engine

A reverse-mode automatic differentiation library written with NumPy and nothing else, plus enough of a neural network stack (layers, losses, SGD, Adam) to train an MNIST classifier to 98% test accuracy. Gradients are differentiable themselves, so the engine also computes Hessian-vector products and tracks the sharpness of the loss surface during training.

## Try it in the browser

`web/` is an interactive page that runs this Python package in the browser through [Pyodide](https://pyodide.org). It is not a JavaScript port. It has three parts:

- **Follow a gradient through the graph.** Type any function of x, y and z to see its computation graph, with forward values in blue and adjoints ∂f/∂node in amber. You can step through the backward pass node by node. Tables compare backprop with finite differences and show the Hessian from double backward.
- **Train a network and watch it learn.** A small MLP learns moons, circles, XOR or a spiral live. The page shows the decision regions, the loss, and the sharpness λ<sub>max</sub> from Hessian-vector power iteration.
- **Draw a digit.** The MNIST model above reads your drawing, and a heat map shows pixel × ∂score/∂pixel.

From the repository root (`math_projects/`):

```bash
python3 serve.py           # then open http://127.0.0.1:8765/
# open http://127.0.0.1:8765/01-autodiff-engine/web/
```

The first load downloads Python and NumPy (about 10 MB) from the jsDelivr CDN. The Python glue the page calls is `web/bridge.py`, and it is covered by `tests/test_bridge.py`.

## Gradient check

Every operator is compared against a central finite difference, `(f(x+h) − f(x−h)) / 2h` with `h = 1e-6`, over every element of every input. The error is `|analytic − numeric| / max(1, |analytic|, |numeric|)`.

| Operator | Max error | Pass (< 1e-6) |
|---|---|---|
| `a + b` | 1.4e-10 | ✅ |
| `a − b` | 3.0e-10 | ✅ |
| `a × b` | 2.1e-10 | ✅ |
| `a ÷ b` | 1.9e-10 | ✅ |
| `a³` | 1.4e-10 | ✅ |
| `exp(a)` | 6.7e-10 | ✅ |
| `log(a)` | 1.1e-10 | ✅ |
| `tanh(a)` | 1.9e-10 | ✅ |
| `relu(a)` | 3.0e-10 | ✅ |
| `A @ B` | 6.9e-10 | ✅ |
| `Aᵀ @ B` | 1.5e-10 | ✅ |
| `sum over axis` | 5.6e-11 | ✅ |
| `mean (keepdims)` | 8.5e-12 | ✅ |
| `reshape` | 1.1e-10 | ✅ |
| `x + bias (broadcast)` | 2.8e-09 | ✅ |
| `softmax cross-entropy` | 2.3e-10 | ✅ |
| `tanh(A@B) · exp(A@B)` | 1.8e-10 | ✅ |

The worst case is 2.8e-9. That is the limit of the finite-difference reference itself: round-off in `f(x±h)` is about `ε·|f| / h ≈ 1e-10` per term, and the broadcast case sums eight of them.

Two more checks run in the test suite against PyTorch in float64. The gradients of a two-layer network with tanh, ReLU, exp and cross-entropy agree to within `1e-10` absolute, and so does a Hessian-vector product through `exp(tanh(XW))`. PyTorch is only used in those tests, never inside the engine.

## MNIST

`scripts/train_mnist.py` trains a 784 → 256 → 128 → 10 ReLU network with Adam (learning rate 1e-3, batch 128, 8 epochs, float32). It takes about 12 seconds on a laptop CPU.

![Training loss and Hessian sharpness](results/mnist_training.png)

| Epoch | Train accuracy | Test accuracy |
|---|---|---|
| 1 | 96.85% | 96.36% |
| 4 | 99.16% | 97.67% |
| 8 | 99.63% | **98.02%** |

The right panel is the largest-magnitude eigenvalue of the loss Hessian on a fixed batch of 1,000 training images, estimated every 200 steps by 20 rounds of power iteration on Hessian-vector products. It peaks early in training, drops by about a factor of four, and then levels off near 2–3.

## The math

**Reverse accumulation.** A computation is a graph of primitive operations. For a scalar loss `L`, the adjoint of each node is `x̄ = ∂L/∂x`. The chain rule says a node's adjoint is the sum over its consumers `y` of `ȳ · ∂y/∂x`, which is a vector-Jacobian product. Walking the graph in reverse topological order, starting from `L̄ = 1`, computes every adjoint in one pass whose cost is a small constant multiple of the forward pass. That is why reverse mode wins for `ℝⁿ → ℝ` maps like a loss function.

**Matrix products.** For `C = AB`, write `L` as a function of `C` and perturb `A`: `dL = tr(C̄ᵀ dC) = tr(C̄ᵀ dA B) = tr((C̄ Bᵀ)ᵀ dA)`. So `Ā = C̄ Bᵀ`, and by the same argument `B̄ = Aᵀ C̄`.

**Broadcasting.** When a `(5,)` bias is added to a `(8, 5)` batch, the bias is used 8 times, once per row. Its adjoint is the sum of the 8 row adjoints. `_unbroadcast` sums the incoming gradient over every axis that broadcasting created or stretched, and there is a test that checks exactly this case.

**Stable softmax.** `log_softmax(z) = (z − m) − log Σ exp(z − m)`, where `m` is the row max. Softmax doesn't change when you shift its inputs, so subtracting `m` changes nothing mathematically. It keeps `exp` from overflowing, and because `m` is treated as a constant it adds nothing to the gradient.

**Hessian-vector products.** For a loss `L(θ)` and a direction `v`, `Hv = ∇_θ (∇_θ L · v)`. Differentiating the scalar `∇L · v` a second time gives `Hv` at about the cost of two backward passes, without ever forming the `n × n` Hessian. Power iteration `v ← Hv / ‖Hv‖` then converges to the eigenvector whose eigenvalue has the largest magnitude.

## How double backward works

Every backward rule is written with `Tensor` operations instead of raw NumPy. Under `backward()` those operations run with graph recording switched off, so they cost the same as NumPy calls. Under `grad(..., create_graph=True)` recording stays on, and the gradient becomes a new graph that can be differentiated again. Second derivatives need no extra code: `tanh`'s backward rule `g · (1 − out²)` is itself made of operations the engine already knows how to differentiate.

## Running it

```bash
pip install numpy matplotlib pytest torch   # torch is only for the cross-check tests
python3 -m pytest                           # 48 tests
python3 scripts/gradcheck_table.py          # writes results/gradcheck.md
python3 scripts/train_mnist.py              # downloads MNIST to data/, writes results/ and the demo's weights
```

## Layout

```
autodiff/
  tensor.py     Tensor, the graph, backprop, grad(), no_grad()
  nn.py         Linear, ReLU, Sequential, MLP, log_softmax, cross_entropy
  optim.py      SGD with momentum, Adam
  gradcheck.py  finite-difference checker
  hessian.py    Hessian-vector products and power iteration
scripts/        MNIST loader, training run, gradient-check table
web/            browser demo: page, scripts, and bridge.py (the Python the page calls)
tests/          operator gradchecks, broadcasting, double backward, PyTorch cross-check, web bridge
```

## Limits

- `matmul` needs operands with at least two dimensions. Reshape vectors to `(n, 1)`.
- `relu` uses 0 as the derivative at exactly 0, which is the usual convention.
- Everything runs on the CPU, one NumPy call at a time. There is no operator fusion and no GPU.

## Next

The stretch goal from the project plan is still open: add forward-mode dual numbers and measure where forward mode beats reverse mode for maps `ℝⁿ → ℝᵐ`. The theory predicts forward mode wins when `n ≪ m`.
