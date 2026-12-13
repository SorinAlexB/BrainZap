# 8.4 An autograd engine from scratch

> Track: **Core** · Time: ~90 min · Prerequisites: [8.3 Backpropagation by hand](../03-backpropagation-by-hand/README.md), [0.5 Functions, classes, and modules](../../00-start-here/05-python-functions-classes-modules/README.md)
>
> You will be able to: explain forward-mode and reverse-mode automatic differentiation and when each is cheaper, build a reverse-mode engine for scalars and then for small arrays, and show that its gradients match PyTorch's on hundreds of random expressions.

**Origin.** Forward-mode automatic differentiation goes back to Wengert's 1964 paper ([Wengert 1964](#references)); reverse mode, the algorithm inside every deep learning framework, to Linnainmaa's 1970 thesis ([Linnainmaa 1976](#references)). The small scalar engine we build is in the style of Andrej Karpathy's teaching library micrograd ([Karpathy 2020](#references)); the code here is written independently.

## Why this matters

In [8.3](../03-backpropagation-by-hand/README.md) you derived a backward pass for one fixed architecture. Change the architecture (add a layer, a skip connection, a normalisation) and you must derive it again. An autograd engine removes that work: you write only the forward computation, and the engine records it and differentiates it. Knowing how the engine works explains PyTorch's behaviour that otherwise looks arbitrary: why `.backward()` needs a scalar, why gradients *accumulate* until you zero them, why in-place operations can break the backward pass, and why training uses far more memory than inference.

## Intuition

Any formula, however long, is computed by a sequence of tiny steps whose derivatives you know: add, multiply, exp, tanh. Write the steps as a graph. For

```text
f(a, b) = (a · b + b) · tanh(a)
```

the graph is:

```mermaid
flowchart LR
    a((a)) --> m["m = a · b"]
    b((b)) --> m
    m --> s["s = m + b"]
    b --> s
    a --> t["t = tanh(a)"]
    s --> f["f = s · t"]
    t --> f
```

To get ∂f/∂a and ∂f/∂b, start at f with "gradient" 1 and walk the graph backwards. Each node knows its local derivatives: for f = s·t, ∂f/∂s = t and ∂f/∂t = s; for s = m + b, both local derivatives are 1; and so on. A node multiplies the gradient arriving from above by its local derivative and *adds* the result into each input's gradient. Note that a and b each feed two nodes, so each collects two contributions.

Take a = 0.5, b = 2. Forward: m = 1, s = 3, t = tanh(0.5) = 0.4621, f = 1.3864. Backward:

| node | gradient df/d(node) | how |
| --- | --- | --- |
| f | 1 | start |
| s | t = 0.4621 | f = s·t |
| t | s = 3 | f = s·t |
| m | 0.4621 | s = m + b, local derivative 1 |
| b | 0.4621 + 0.4621 · a = 0.6932 | from s (local 1) plus from m (local a) |
| a | 0.4621 · b + 3 · (1 − t²) = 0.9242 + 2.3594 = 3.2836 | from m (local b) plus from t (local 1 − tanh²) |

That table is the whole algorithm. An engine just does it automatically, in the right order.

## The idea, precisely

**The chain rule on a graph.** Let the computation be a sequence of intermediate variables v₁, ..., v_K, each a simple function of earlier ones, with output L = v_K. Define the **adjoint** v̄ᵢ = ∂L/∂vᵢ. Then

```text
v̄_K = 1
v̄ᵢ  = Σ over every node j that uses vᵢ of  v̄ⱼ · ∂vⱼ/∂vᵢ
```

Each term needs only the adjoint of a later node and a local derivative. So if we visit nodes in reverse **topological order** (every node after all the nodes that use it), each v̄ᵢ is complete by the time we need it. The sum is why engines accumulate with `+=`.

**Forward mode versus reverse mode.** For a function f: ℝⁿ → ℝᵐ with Jacobian J (m × n):

- *Forward mode* pushes a derivative forward alongside each value: pick a direction u ∈ ℝⁿ, and every intermediate carries its value and its directional derivative. One pass gives the Jacobian–vector product J u. The full Jacobian takes n passes, one per input. A neat implementation uses **dual numbers** a + bε with ε² = 0: then f(a + ε) = f(a) + f′(a)ε, so evaluating with duals returns the derivative in the ε part.
- *Reverse mode* runs the program forward, records the graph, then propagates adjoints backward. One backward pass gives the vector–Jacobian product vᵀ J. The full Jacobian takes m passes, one per output.

Training has n = millions of parameters and m = 1 loss, so reverse mode wins by a factor of about n. That is why reverse mode, under the name backpropagation, runs deep learning. Its cost is memory: every intermediate value must be stored until the backward pass reaches it.

Both are different from **symbolic differentiation** (manipulating formulas, which can blow up in size) and **numerical differentiation** (finite differences, which cost n + 1 or 2n evaluations and, because of rounding, give only about half to two thirds of the available digits). Automatic differentiation is exact up to floating-point rounding, like symbolic, and cheap, like a few evaluations.

**What each operation must provide.** A forward rule (compute the value) and a backward rule (given the output's adjoint, add to the inputs' adjoints):

| operation | forward | backward (ḡ is the output's adjoint) |
| --- | --- | --- |
| c = a + b | a + b | ā += ḡ, b̄ += ḡ |
| c = a · b | a · b | ā += b·ḡ, b̄ += a·ḡ |
| c = aᵏ (constant k) | aᵏ | ā += k·aᵏ⁻¹·ḡ |
| c = exp(a) | eᵃ | ā += c·ḡ |
| c = ln(a) | ln a | ā += ḡ / a |
| c = tanh(a) | tanh a | ā += (1 − c²)·ḡ |
| c = relu(a) | max(0, a) | ā += [a > 0]·ḡ |
| C = A @ B | A B | Ā += Ḡ Bᵀ, B̄ += Aᵀ Ḡ |
| c = sum(A) | Σ A | Ā += ḡ (copied to every entry) |

Subtraction and division need no rules of their own: a − b = a + (−1)·b and a / b = a · b⁻¹.

**Broadcasting.** When an array of shape (3,) is added to one of shape (4, 3), NumPy implicitly copies it 4 times. Each original entry was used 4 times, so its adjoint is the *sum* over the copied axis. The backward rule for any broadcasting operation ends by summing the incoming gradient down to the input's original shape. This is the same reason db = Σₙ dZ in 8.3.

## Build it

The scalar engine is in [`src/scalar_autograd.py`](src/scalar_autograd.py), the array engine in [`src/tensor_autograd.py`](src/tensor_autograd.py).

### Step 1: the smallest working engine

Here is the core idea in one short class: a `Value` that stores its number, its gradient, its parents, and a closure that applies its backward rule.

```python
import math

class TinyValue:
    def __init__(self, data, parents=()):
        self.data, self.grad, self._parents = data, 0.0, parents
        self._backward = lambda: None

    def __add__(self, other):
        out = TinyValue(self.data + other.data, (self, other))
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        out = TinyValue(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = TinyValue(t, (self,))
        def _backward():
            self.grad += (1 - t * t) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        order, seen = [], set()
        def visit(v):                      # depth-first: parents before children
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    visit(p)
                order.append(v)
        visit(self)
        self.grad = 1.0
        for v in reversed(order):          # children before parents
            v._backward()

a, b = TinyValue(0.5), TinyValue(2.0)
f = (a * b + b) * a.tanh()
f.backward()
print(f"f = {f.data:.4f}, df/da = {a.grad:.4f}, df/db = {b.grad:.4f}")
```

Expected output:

```text
f = 1.3864, df/da = 3.2836, df/db = 0.6932
```

The same numbers as the table. The full `Value` class adds the other operations, a `relu` and `sigmoid`, the reflected operators so `2 * v` works, and an iterative topological sort so that graphs with tens of thousands of nodes do not hit Python's recursion limit.

### Step 2: the full scalar engine on a messier expression

```python
from scalar_autograd import Value, Dual, forward_mode_gradient, ScalarMLP

x, y = Value(1.5), Value(-0.8)
g = (x * y).exp() / (1 + y ** 2) + (x - y).relu() * x.sigmoid() - (x * x + 1).log()
g.backward()
print(f"g = {g.data:.6f}, dg/dx = {x.grad:.6f}, dg/dy = {y.grad:.6f}")
```

Expected output:

```text
g = 0.885421, dg/dx = 0.090610, dg/dy = -0.362916
```

We check these against PyTorch in "Use it".

### Step 3: forward mode with dual numbers

The same derivative, computed the other way. Seeding `dot = 1` on one input makes every intermediate carry its derivative with respect to that input.

```python
def h(x, y):
    return (x * y).exp() / (1 + y * y) + (x * x + 1).log() * (x - y).tanh()

grad_fwd = forward_mode_gradient(h, [1.5, -0.8])      # 2 passes: one per input

xv, yv = Value(1.5), Value(-0.8)
hv = (xv * yv).exp() / (1 + yv * yv) + (xv * xv + 1).log() * (xv - yv).tanh()
hv.backward()                                          # 1 backward pass for both
print("forward mode:", [round(g_, 6) for g_ in grad_fwd])
print("reverse mode:", [round(xv.grad, 6), round(yv.grad, 6)])
```

Expected output:

```text
forward mode: [0.804232, 0.408206]
reverse mode: [0.804232, 0.408206]
```

Two inputs, so forward mode needed two passes. With a million parameters it would need a million.

### Step 4: train a tiny network with nothing but `Value`

A 2 → 8 → 8 → 1 tanh network (105 parameters) on 40 points of the two-moons dataset, with the hinge loss max(0, 1 − y·score) and labels ±1. Every forward pass builds a fresh graph of about 8,700 `Value` nodes. (The accuracy printed at each step is for the scores computed before that step's update.)

```python
from sklearn.datasets import make_moons

X_m, y_m = make_moons(40, noise=0.1, random_state=0)
y_m = 2 * y_m - 1
net = ScalarMLP([2, 8, 8, 1], seed=0)
params = net.parameters()
print("parameters:", len(params))

for step in range(80):
    scores = [net(list(xi)) for xi in X_m]
    loss = sum(((1 - yi * s).relu() for yi, s in zip(y_m, scores)), Value(0.0)) * (1 / len(X_m))
    loss.backward()
    for p in params:
        p.data -= 0.5 * p.grad
    if step % 20 == 0 or step == 79:
        acc = sum((s.data > 0) == (yi > 0) for s, yi in zip(scores, y_m)) / len(y_m)
        print(f"step {step:>2}: loss {loss.data:.4f}, accuracy {acc:.3f}")
```

Expected output:

```text
parameters: 105
step  0: loss 0.6637, accuracy 0.700
step 20: loss 0.3760, accuracy 0.850
step 40: loss 0.3717, accuracy 0.875
step 60: loss 0.1911, accuracy 0.925
step 79: loss 0.1521, accuracy 0.925
```

This takes a few seconds, almost all of it Python overhead for the scalar nodes. That is the motivation for the next step.

### Step 5: the same idea on arrays

`Tensor` holds a NumPy array per node, so one `@` node stands for an entire matrix product and its backward rule is two matrix products. Broadcasting is undone by summing gradients back to the input's shape.

```python
import numpy as np
from tensor_autograd import Tensor, cross_entropy

W = Tensor(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))   # (3, 2)
bias = Tensor(np.array([0.5, -0.5]))                         # (2,), broadcast over 3 rows
out = (W + bias).sum()
out.backward()
print("bias grad:", bias.grad, " (each bias entry was used 3 times)")
```

Expected output:

```text
bias grad: [3. 3.]  (each bias entry was used 3 times)
```

Now the digit classifier from 8.3 again, but this time we write only the forward pass:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X_dig, y_dig = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X_dig / 16.0, y_dig, test_size=0.25,
                                          random_state=0, stratify=y_dig)
rng = np.random.default_rng(0)
W1, b1 = Tensor(rng.normal(0, 1 / 8, (64, 32))), Tensor(np.zeros(32))
W2, b2 = Tensor(rng.normal(0, 1 / np.sqrt(32), (32, 10))), Tensor(np.zeros(10))
tensor_params = [W1, b1, W2, b2]

def model(X):
    return (Tensor(X) @ W1 + b1).relu() @ W2 + b2

for epoch in range(20):
    order = rng.permutation(len(X_tr))
    for start in range(0, len(X_tr) - 63, 64):          # full batches of 64 only
        idx = order[start:start + 64]
        loss = cross_entropy(model(X_tr[idx]), y_tr[idx])
        loss.backward()
        for p in tensor_params:
            p.data -= 0.5 * p.grad
    if epoch % 5 == 4:
        train_loss = float(cross_entropy(model(X_tr), y_tr).data)
        acc = (model(X_te).data.argmax(axis=1) == y_te).mean()
        print(f"epoch {epoch + 1:>2}: train loss {train_loss:.4f}, test accuracy {acc:.3f}")
```

Expected output:

```text
epoch  5: train loss 0.1865, test accuracy 0.927
epoch 10: train loss 0.0960, test accuracy 0.960
epoch 15: train loss 0.0881, test accuracy 0.969
epoch 20: train loss 0.0530, test accuracy 0.973
```

Twenty epochs in a fraction of a second, and no hand-written backward pass for the model: only the engine's per-operation rules.

## Use it

PyTorch's autograd is a production version of the same design: tensors record the operation that produced them (`grad_fn`), and `.backward()` walks that graph in reverse topological order.

```python
import torch

xt = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
yt = torch.tensor(-0.8, dtype=torch.float64, requires_grad=True)
gt = (xt * yt).exp() / (1 + yt ** 2) + torch.relu(xt - yt) * torch.sigmoid(xt) - torch.log(xt * xt + 1)
gt.backward()
print(f"torch: g = {gt.item():.6f}, dg/dx = {xt.grad.item():.6f}, dg/dy = {yt.grad.item():.6f}")
print("graph node that produced g:", type(gt.grad_fn).__name__)
```

Expected output:

```text
torch: g = 0.885421, dg/dx = 0.090610, dg/dy = -0.362916
graph node that produced g: SubBackward0
```

One expression is not a test. [`src/autograd_fuzz.py`](src/autograd_fuzz.py) generates random programs of 25 operations over 4 inputs and runs each one, unchanged, on `Value` objects and on torch tensors (both support the same operators and methods).

```python
import random
from autograd_fuzz import random_program, run_program

worst = 0.0
for seed in range(200):
    prog = random_program(n_inputs=4, n_ops=25, seed=seed)
    xs = [random.Random(1000 + seed).uniform(-2, 2) for _ in range(4)]
    ours = [Value(v) for v in xs]
    run_program(prog, ours).backward()
    theirs = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in xs]
    run_program(prog, theirs).backward()
    for o, t in zip(ours, theirs):
        t_grad = 0.0 if t.grad is None else t.grad.item()   # None: input unused by this program
        worst = max(worst, abs(o.grad - t_grad))
print(f"200 random programs, worst gradient difference: {worst:.1e}")
```

Expected output:

```text
200 random programs, worst gradient difference: 2.8e-14
```

One behaviour differs on purpose. Our `backward()` resets every gradient before it runs. PyTorch *accumulates* into `.grad` across calls, which lets you sum gradients over several small batches, but means you must zero them between optimisation steps:

```python
w = torch.tensor(3.0, requires_grad=True)
for _ in range(3):
    (w * w).backward()                # d(w^2)/dw = 6 each time
print("after 3 backward calls without zeroing:", w.grad.item())
w.grad = None                         # what optimizer.zero_grad() does
(w * w).backward()
print("after zeroing and one call:", w.grad.item())
```

Expected output:

```text
after 3 backward calls without zeroing: 18.0
after zeroing and one call: 6.0
```

## Common mistakes

- **Overwriting instead of accumulating.** Writing `self.grad = out.grad` instead of `+=` gives wrong gradients whenever a value is used twice (as a and b are above). It passes tests on expressions where every input is used once, so test with reuse.
- **Running the backward rules in the wrong order.** A node's `_backward` must run only after every node that uses it has run, or its adjoint is incomplete. Use a topological sort; do not rely on creation order across branches.
- **Forgetting to undo broadcasting.** The gradient of a broadcast bias must be summed back to the bias's shape. Without it you get a shape error at best and a silently wrong update at worst.
- **Calling backward on a non-scalar.** Reverse mode computes vᵀJ; for a vector output you must say what v is. PyTorch raises "grad can be implicitly created only for scalar outputs"; reduce to a scalar loss first, or pass the vector to `backward(v)`.
- **Not zeroing gradients in PyTorch.** Gradients from previous steps keep adding up, so the effective step grows each iteration. Call `optimizer.zero_grad()` (or set `.grad = None`) every step.

## Summary

- Automatic differentiation applies the chain rule to the recorded sequence of elementary operations; it is exact up to rounding, unlike finite differences.
- Forward mode computes J u in one pass per input; reverse mode computes vᵀ J in one pass per output. One scalar loss and many parameters means reverse mode.
- An engine needs, per operation, a forward rule and a backward rule that adds to the inputs' adjoints; then a reverse topological walk from the output.
- Gradients accumulate (`+=`) where a value is used more than once; broadcast inputs get the sum over broadcast axes.
- PyTorch's autograd is the same design at scale: `grad_fn` graphs, `.backward()` on a scalar, and gradients that accumulate until zeroed.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Wengert, R. E. (1964). A simple automatic derivative evaluation program. *Communications of the ACM*, 7(8), 463–464. https://doi.org/10.1145/355586.364791
- Linnainmaa, S. (1976). Taylor expansion of the accumulated rounding error. *BIT Numerical Mathematics*, 16(2), 146–160. https://doi.org/10.1007/BF01931367
- Baydin, A. G., Pearlmutter, B. A., Radul, A. A., Siskind, J. M. (2018). Automatic differentiation in machine learning: a survey. *Journal of Machine Learning Research*, 18(153), 1–43. https://jmlr.org/papers/v18/17-468.html
- Karpathy, A. (2020). micrograd: a tiny scalar-valued autograd engine. https://github.com/karpathy/micrograd
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32*. https://arxiv.org/abs/1912.01703
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Appendix A, "Autodiff".
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 5.6.2, "Automatic Differentiation". https://mml-book.com
