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
