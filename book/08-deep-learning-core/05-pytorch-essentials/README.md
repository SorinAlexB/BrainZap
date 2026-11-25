# 8.5 PyTorch essentials

> Track: **Core** · Time: ~90 min · Prerequisites: [8.4 An autograd engine from scratch](../04-autograd-from-scratch/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: create and reshape tensors without surprises about dtype, views and broadcasting; use autograd, `no_grad` and `detach` correctly; define a model as an `nn.Module`; feed it with a `Dataset` and `DataLoader`; and write, from memory, a training loop that you can prove matches a hand-written one.

**Origin.** PyTorch was released by Facebook AI Research in 2017 and described in [Paszke et al. 2019](#references). It grew out of the Lua library Torch, and its define-by-run autograd (the graph is recorded as ordinary Python code runs, as in the engine of [8.4](../04-autograd-from-scratch/README.md)) followed Chainer ([Tokui et al. 2015](#references)). This chapter uses PyTorch 2.x (checked with 2.15, as of November 2026).

## Why this matters

From here on, every chapter that trains a network uses PyTorch. Almost every PyTorch bug a beginner hits comes from five places: a float64 array where float32 was expected, a view that silently shares memory, an operation that broadcasts when you thought it would fail, gradients that accumulate because nobody zeroed them, and a model left in training mode during evaluation. This chapter covers each one, and ends with a training loop you will reuse for the rest of the book.

## Intuition

PyTorch is three layers stacked on each other:

1. **Tensors**: NumPy-like arrays that can also live on a GPU.
2. **Autograd**: tensors that remember how they were computed, so `.backward()` can differentiate them (exactly the engine of 8.4, written in C++).
3. **Building blocks**: `nn.Module` for models, `torch.optim` for update rules, `Dataset` and `DataLoader` for feeding data in batches.

The training loop glues them together, and it is the same five lines for every model in this book:

```text
for xb, yb in loader:              # 1. get a batch
    optimizer.zero_grad()          # 2. clear old gradients
    loss = loss_fn(model(xb), yb)  # 3. forward pass, recording the graph
    loss.backward()                # 4. backward pass, filling p.grad
    optimizer.step()               # 5. update every parameter
```

## The idea, precisely

**Tensors.** A tensor has a `shape`, a `dtype` and a `device`. The defaults matter:

| created from | default dtype |
| --- | --- |
| Python floats, `torch.randn`, `torch.zeros` | `torch.float32` |
| Python ints | `torch.int64` |
| a NumPy float array | `torch.float64` (NumPy's default) |

Neural network weights are float32 by default, labels for classification losses must be int64 (`torch.long`), and mixing float64 inputs with float32 weights raises a dtype error. `torch.from_numpy(a)` shares memory with `a` (no copy), so changing one changes the other; `torch.tensor(a)` copies.

Many operations (`view`, slicing, `transpose`, `.T`) return a **view**: a new tensor object pointing at the same memory with different shape or strides. Writing into a view writes into the original. `reshape` returns a view when it can and a copy otherwise; `.clone()` always copies.

**Broadcasting** follows NumPy's rule: align shapes from the right; two sizes are compatible if they are equal or one of them is 1; a missing dimension counts as 1. So (64, 10) + (10,) works, (64, 10) + (64,) fails, and (64, 1) + (1, 10) silently becomes (64, 10), which is the classic way to create a wrong loss from a target shaped (N,) and a prediction shaped (N, 1).

**Autograd.** A tensor created with `requires_grad=True` is a **leaf**; any tensor computed from it records its `grad_fn`. Calling `.backward()` on a scalar walks the graph and *adds* each gradient into the leaves' `.grad`. Three tools control recording:

- `with torch.no_grad():` computes without recording a graph. Use it for evaluation and for manual parameter updates.
- `t.detach()` returns a tensor with the same data that is cut off from the graph; gradients will not flow through it.
- `model.eval()` / `model.train()` do *not* affect autograd. They switch layers such as dropout and batch norm between their training and evaluation behaviour ([8.9](../09-normalization/README.md), [8.10](../10-regularization-for-deep-nets/README.md)).

**Modules.** An `nn.Module` is a container of parameters and sub-modules with a `forward` method. Assigning an `nn.Parameter` or another module as an attribute in `__init__` registers it, so `model.parameters()` finds it and `model.state_dict()` saves it. You call `model(x)`, not `model.forward(x)`: the call runs hooks and then `forward`.

**Data.** A map-style `Dataset` needs `__len__` and `__getitem__(i)` returning one example. A `DataLoader` draws indices (shuffled if `shuffle=True`), fetches the examples, and stacks them into batch tensors. Passing a seeded `torch.Generator` makes the shuffling order reproducible.

**Losses and optimisers.** `nn.CrossEntropyLoss` takes raw logits of shape (N, K) and integer labels of shape (N,); it applies log-softmax itself (see [8.6](../06-loss-functions/README.md)). An optimiser is constructed with the parameters it updates; `step()` reads each `p.grad` and updates `p` in place; `zero_grad()` resets the gradients (to `None` by default in PyTorch 2.x).

## Build it

The reusable pieces are in [`src/torch_essentials.py`](src/torch_essentials.py).

One practical setting first. For models this small, PyTorch's multi-threading costs more than it saves (starting threads for a 64 × 64 matrix product is pure overhead), so every chapter in this part uses one thread. With larger models, leave the default.

```python
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.manual_seed(0)
```

### Step 1: tensors, dtypes, views

```python
a = np.array([1.0, 2.0, 3.0])
t_shared = torch.from_numpy(a)       # shares memory, dtype float64
t_copy = torch.tensor(a)             # copies
a[0] = 100.0
print(t_shared.dtype, t_shared[0].item(), t_copy[0].item())
print(torch.tensor([1.0, 2.0]).dtype, torch.tensor([1, 2]).dtype)

m = torch.arange(6).reshape(2, 3)
v = m.T                              # a view: same memory, different strides
v[0, 1] = -1
print(m)
print("m contiguous:", m.is_contiguous(), " m.T contiguous:", v.is_contiguous())
```

Expected output:

```text
torch.float64 100.0 1.0
torch.float32 torch.int64
tensor([[ 0,  1,  2],
        [-1,  4,  5]])
m contiguous: True  m.T contiguous: False
```

Writing to `v[0, 1]` changed `m[1, 0]`: the transpose is a view.

### Step 2: broadcasting, the useful kind and the dangerous kind

```python
logits = torch.zeros(4, 3)
bias = torch.tensor([1.0, 2.0, 3.0])
print((logits + bias).shape)                     # (4, 3) + (3,): bias added to every row

pred = torch.tensor([[1.0], [2.0], [3.0]])       # shape (3, 1), e.g. a regression head
target = torch.tensor([1.0, 2.0, 3.0])           # shape (3,)
print("pred - target has shape", tuple((pred - target).shape))
print("wrong MSE:", ((pred - target) ** 2).mean().item(),
      " right MSE:", ((pred.squeeze(1) - target) ** 2).mean().item())
```

Expected output:

```text
torch.Size([4, 3])
pred - target has shape (3, 3)
wrong MSE: 1.3333333730697632  right MSE: 0.0
```

(The value is printed in float32, hence the trailing digits.) A perfect prediction scores a positive MSE because (3, 1) − (3,) broadcasts to a 3 × 3 table of every prediction minus every target. `nn.MSELoss` warns about this; your own formulas will not.

### Step 3: autograd, `no_grad` and `detach`

```python
w = torch.tensor([1.0, -2.0], requires_grad=True)
x = torch.tensor([3.0, 0.5])
y = (w * x).sum() ** 2               # (3 - 1)^2 = 4
print("y =", y.item(), " grad_fn:", type(y.grad_fn).__name__, " leaf:", w.is_leaf, y.is_leaf)
y.backward()
print("dy/dw =", w.grad)             # 2 (w.x) x = 2 * 2 * [3, 0.5]

with torch.no_grad():
    z = w * 2
print("recorded under no_grad?", z.requires_grad)
print("detach keeps the data, drops the graph:", w.detach().requires_grad)
```

Expected output:

```text
y = 4.0  grad_fn: PowBackward0  leaf: True False
dy/dw = tensor([12.,  2.])
recorded under no_grad? False
detach keeps the data, drops the graph: False
```

### Step 4: a training loop with raw tensors

Before using any building blocks, train a 64 → 64 → 10 network on the digits with nothing but tensors and autograd. We create the weights by hand, compute the loss by hand (log-softmax and the mean negative log-likelihood), and update under `no_grad`.

```python
from torch_essentials import digits_split, ArrayDataset, make_loaders, MLP, train_one_epoch, evaluate, fit

X_tr, X_te, y_tr, y_te = digits_split()
Xtr_t, ytr_t = torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr)
Xte_t, yte_t = torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te)

torch.manual_seed(0)
W1 = (torch.randn(64, 64) / 8).requires_grad_()
b1 = torch.zeros(64, requires_grad=True)
W2 = (torch.randn(64, 10) / 8).requires_grad_()
b2 = torch.zeros(10, requires_grad=True)
raw_params = [W1, b1, W2, b2]
init_copy = [p.detach().clone() for p in raw_params]      # kept for the comparison in "Use it"

def raw_forward(X):
    return torch.relu(X @ W1 + b1) @ W2 + b2

def raw_loss(logits, y):
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -log_probs[torch.arange(len(y)), y].mean()

g = torch.Generator().manual_seed(0)
for epoch in range(10):
    perm = torch.randperm(len(ytr_t), generator=g)
    for start in range(0, len(perm), 64):
        idx = perm[start:start + 64]
        loss = raw_loss(raw_forward(Xtr_t[idx]), ytr_t[idx])
        loss.backward()
        with torch.no_grad():
            for p in raw_params:
                p -= 0.1 * p.grad
                p.grad = None
with torch.no_grad():
    acc = (raw_forward(Xte_t).argmax(1) == yte_t).float().mean().item()
print(f"raw tensors, 10 epochs: test accuracy {acc:.3f}")
```

Expected output:

```text
raw tensors, 10 epochs: test accuracy 0.918
```

Plain SGD at learning rate 0.1 reaches about 92% in 10 epochs. Everything else in PyTorch is convenience around these lines.

### Step 5: the same model as an `nn.Module`

```python
class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(64, 64)    # registered: an attribute that is a Module
        self.out = nn.Linear(64, 10)

    def forward(self, x):
        return self.out(torch.relu(self.hidden(x)))

net = TwoLayer()
for name, p in net.named_parameters():
    print(f"{name:<14} {tuple(p.shape)}")
print("total parameters:", sum(p.numel() for p in net.parameters()))
```

Expected output:

```text
hidden.weight  (64, 64)
hidden.bias    (64,)
out.weight     (10, 64)
out.bias       (10,)
total parameters: 4810
```

Note the weight shapes: `nn.Linear(64, 10)` stores (out, in) = (10, 64) and computes x Wᵀ + b.

### Step 6: `Dataset` and `DataLoader`

```python
train_loader, test_loader = make_loaders(batch_size=64, seed=0)
xb, yb = next(iter(train_loader))
print("batch:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype)
print("batches per epoch:", len(train_loader), " training examples:", len(train_loader.dataset))
```

Expected output:

```text
batch: (64, 64) torch.float32 (64,) torch.int64
batches per epoch: 22  training examples: 1347
```

The last of the 22 batches has 1347 − 21·64 = 3 examples; pass `drop_last=True` to skip it. Drawing this one batch advanced the loader's random generator, so the shuffles in the next step continue from there.

### Step 7: the standard loop

`train_one_epoch`, `evaluate` and `fit` in `src/` are the five-line loop plus bookkeeping. We add momentum to SGD here (it is explained in [8.8](../08-optimizers/README.md)); it trains faster than the plain SGD of Step 4. Read them once: `evaluate` switches to `model.eval()` and runs under `torch.no_grad()`, and `train_one_epoch` switches back with `model.train()`.

```python
torch.manual_seed(0)
model = MLP([64, 64, 10])
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
history = fit(model, train_loader, test_loader, optimizer, epochs=10)
for row in history[::3]:
    print(f"epoch {row['epoch']:>2}: train loss {row['train_loss']:.4f}, "
          f"test loss {row['test_loss']:.4f}, test accuracy {row['test_acc']:.3f}")
```

Expected output:

```text
epoch  1: train loss 1.9967, test loss 1.1586, test accuracy 0.687
epoch  4: train loss 0.1794, test loss 0.1616, test accuracy 0.956
epoch  7: train loss 0.1120, test loss 0.1453, test accuracy 0.964
epoch 10: train loss 0.0607, test loss 0.1220, test accuracy 0.962
```

### Step 8: save and reload

A `state_dict` maps parameter names to tensors. Save it, not the whole model object. We write to an in-memory buffer here; with a real file you would pass a path such as `"digits_mlp.pt"`.

```python
import io

buffer = io.BytesIO()
torch.save(model.state_dict(), buffer)
buffer.seek(0)
restored = MLP([64, 64, 10])
restored.load_state_dict(torch.load(buffer))
restored.eval()
with torch.no_grad():
    same = torch.equal(restored(Xte_t), model.eval()(Xte_t))
print("reloaded model gives identical outputs:", same)
```

Expected output:

```text
reloaded model gives identical outputs: True
```

## Use it

Is the `nn.Module` + `DataLoader` + `optim.SGD` stack really doing what our raw loop did? Make the comparison exact: copy the raw loop's initial weights into an `nn.Module`, feed it the same batches in the same order, and use plain SGD with the same learning rate. Then compare the trained weights.

```python
torch.manual_seed(0)
twin = TwoLayer()
with torch.no_grad():                       # nn.Linear stores (out, in): transpose our (in, out)
    twin.hidden.weight.copy_(init_copy[0].T)
    twin.hidden.bias.copy_(init_copy[1])
    twin.out.weight.copy_(init_copy[2].T)
    twin.out.bias.copy_(init_copy[3])
opt = torch.optim.SGD(twin.parameters(), lr=0.1)
loss_fn = nn.CrossEntropyLoss()

g = torch.Generator().manual_seed(0)        # same seed: same permutations as the raw loop
for epoch in range(10):
    perm = torch.randperm(len(ytr_t), generator=g)
    for start in range(0, len(perm), 64):
        idx = perm[start:start + 64]
        opt.zero_grad()
        loss_fn(twin(Xtr_t[idx]), ytr_t[idx]).backward()
        opt.step()

diff = max((twin.hidden.weight.T - W1).abs().max().item(), (twin.out.weight.T - W2).abs().max().item(),
           (twin.hidden.bias - b1).abs().max().item(), (twin.out.bias - b2).abs().max().item())
print(f"largest weight difference after 10 epochs (220 steps): {diff:.1e}")
```

Expected output (float32 rounding; the exact value may vary slightly):

```text
largest weight difference after 10 epochs (220 steps): 2.4e-07
```

The two runs agree to float32 rounding (`nn.Linear` and `x @ W + b` sum their products in a slightly different order). `nn.CrossEntropyLoss` is our log-softmax loss, `optim.SGD` is `p -= lr * p.grad`, and `zero_grad` is `p.grad = None`.

## Common mistakes

- **Not zeroing gradients.** Without `optimizer.zero_grad()` each step uses the sum of all gradients so far. Training may still "work" for a while, which makes the bug hard to see.
- **Evaluating in training mode or with the graph on.** Forgetting `model.eval()` keeps dropout active and makes batch norm use batch statistics; forgetting `torch.no_grad()` stores a graph for every evaluation batch and wastes memory. Use both.
- **Accumulating the graph across steps.** `total_loss += loss` keeps every step's graph alive and grows memory each iteration. Use `loss.item()` for logging.
- **Wrong dtype or shape for the targets.** `nn.CrossEntropyLoss` wants logits (N, K) float and labels (N,) int64, not one-hot vectors and not softmax probabilities. Regression targets of shape (N,) against predictions (N, 1) broadcast to (N, N).
- **Modifying a tensor in place that autograd still needs.** `x.relu_()` or `x += 1` on a tensor saved for the backward pass raises "one of the variables needed for gradient computation has been modified by an inplace operation". Use the out-of-place version.

## Summary

- Tensors carry shape, dtype (float32 weights, int64 labels) and device; `from_numpy` shares memory; transposes and slices are views.
- Autograd records the graph from tensors with `requires_grad=True`; `.backward()` accumulates into `.grad`; use `no_grad` for updates and evaluation, `detach` to cut a tensor out of the graph.
- `nn.Module` registers parameters assigned as attributes; `nn.Linear(in, out)` stores weight (out, in).
- `Dataset` returns one example; `DataLoader` batches and (with a seeded generator) reproducibly shuffles.
- The loop: `zero_grad`, forward, loss, `backward`, `step`; evaluate with `model.eval()` under `torch.no_grad()`. It matches a raw-tensor loop to float32 rounding.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Paszke, A., Gross, S., Massa, F., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32*. https://arxiv.org/abs/1912.01703
- Tokui, S., Oono, K., Hido, S., Clayton, J. (2015). Chainer: a next-generation open source framework for deep learning. *Workshop on Machine Learning Systems (LearningSys), NeurIPS 2015*.
- PyTorch documentation: Tensors, Autograd mechanics, `torch.utils.data`. https://pytorch.org/docs/stable/
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 10, "Building Neural Networks with PyTorch".
