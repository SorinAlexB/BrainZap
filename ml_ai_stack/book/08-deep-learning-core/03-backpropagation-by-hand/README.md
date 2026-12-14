# 8.3 Backpropagation by hand

> Track: **Core** · Time: ~90 min · Prerequisites: [8.2 Multilayer perceptrons](../02-multilayer-perceptron/README.md), [2.11 The chain rule and Jacobians](../../02-math-foundations/11-chain-rule-and-jacobians/README.md), [2.15 Optimization and gradient descent](../../02-math-foundations/15-gradient-descent/README.md)
>
> You will be able to: compute every gradient of a small network by hand with the chain rule, write the four matrix formulas of backpropagation for a batch, verify them with finite differences and `torch.autograd`, and train a digit classifier with nothing but NumPy.

**Origin.** Reverse-mode differentiation of a computation was described by Seppo Linnainmaa in his 1970 master's thesis ([Linnainmaa 1976](#references) is the journal version), and Paul Werbos proposed using it to train neural networks in his 1974 PhD thesis ([Werbos 1974](#references)). It became the standard way to train networks after Rumelhart, Hinton and Williams showed in 1986 that it makes hidden units learn useful internal representations ([Rumelhart et al. 1986](#references)).

## Why this matters

Training a network means gradient descent, and gradient descent needs the derivative of the loss with respect to every weight. A modest network has millions of weights. Nudging each weight and re-running the network (finite differences) would cost millions of forward passes per step. Backpropagation gets all of them in one backward sweep that costs about as much as the forward pass. Every framework does this for you, but when a model refuses to learn (gradients that vanish, explode, or are silently wrong) you need to know what the backward pass is computing to find out why.

## Intuition

The chain rule says that if a change in w changes z, and a change in z changes L, then the effect of w on L is the product of the two effects: dL/dw = (dL/dz)·(dz/dw). A network is a long chain of such steps, so the derivative of the loss with respect to an early weight is a product of many local derivatives.

Backpropagation organises that product so nothing is computed twice. Run the network forward and remember every intermediate value. Then walk backwards from the loss. At each node, take the gradient arriving from above ("how much does the loss change if this node's output changes?") and multiply it by the node's local derivative to get the gradient for each of its inputs. A node that feeds several later nodes adds up the gradients coming back from all of them.

Here is the network we will differentiate by hand: two inputs, two sigmoid hidden units, one sigmoid output, and the binary cross-entropy loss.

```mermaid
flowchart LR
    x["x = (0.5, −1.0)"] --> z1["z₁ = x W₁ + b₁"]
    z1 --> h["h = σ(z₁)"]
    h --> z2["z₂ = h · w₂ + b₂"]
    z2 --> yh["ŷ = σ(z₂)"]
    yh --> L["L = −[y ln ŷ + (1 − y) ln(1 − ŷ)]"]
    L -. "dL/dz₂ = ŷ − y" .-> z2
    z2 -. "dL/dh = dL/dz₂ · w₂" .-> h
    h -. "dL/dz₁ = dL/dh ⊙ σ′(z₁)" .-> z1
```

Solid arrows are the forward pass; dotted arrows carry gradients backwards.

## The idea, precisely

### The worked example

Input x = (0.5, −1.0), label y = 1. Weights (W₁[i, j] connects input i to hidden unit j):

```text
W₁ = [[ 0.4, −0.2],      b₁ = (0.1, −0.1)
      [ 0.3,  0.6]]
w₂ = (0.7, −0.5)         b₂ = 0.2
```

Facts we use: σ(z) = 1/(1 + e⁻ᶻ), and its derivative σ′(z) = σ(z)(1 − σ(z)) (differentiate (1 + e⁻ᶻ)⁻¹ and simplify). All numbers below are computed at full precision and shown rounded to 4 decimals.

**Forward pass.**

```text
z₁,₁ = 0.5·0.4 + (−1.0)·0.3 + 0.1           = 0.2 − 0.3 + 0.1  =  0.0000
z₁,₂ = 0.5·(−0.2) + (−1.0)·0.6 + (−0.1)     = −0.1 − 0.6 − 0.1 = −0.8000
h₁   = σ(0.0)  = 0.5000
h₂   = σ(−0.8) = 1 / (1 + e^0.8) = 1 / 3.2255                  =  0.3100
z₂   = 0.7·0.5000 + (−0.5)·0.3100 + 0.2     = 0.35 − 0.1550 + 0.2 = 0.3950
ŷ    = σ(0.3950)                                               =  0.5975
L    = −ln(0.5975)        (y = 1, so only the first term remains)  =  0.5150
```

**Backward pass**, from the loss down.

*Output pre-activation.* For y = 1, dL/dŷ = −1/ŷ = −1.6737, and dŷ/dz₂ = ŷ(1 − ŷ) = 0.5975 · 0.4025 = 0.2405. Their product is

```text
dL/dz₂ = −1.6737 · 0.2405 = −0.4025
```

which equals ŷ − y = 0.5975 − 1. This is not a coincidence: for a sigmoid output with cross-entropy loss, dL/dz₂ = ŷ − y for either label (multiply out −[y/ŷ − (1 − y)/(1 − ŷ)]·ŷ(1 − ŷ)). The awkward 1/ŷ cancels, which is one reason this pair is always used together.

*Output layer parameters.* z₂ = h₁w₂,₁ + h₂w₂,₂ + b₂, so dz₂/dw₂,ⱼ = hⱼ and dz₂/db₂ = 1:

```text
dL/dw₂,₁ = −0.4025 · 0.5000 = −0.2013
dL/dw₂,₂ = −0.4025 · 0.3100 = −0.1248
dL/db₂   = −0.4025
```

*Hidden activations.* dz₂/dhⱼ = w₂,ⱼ:

```text
dL/dh₁ = −0.4025 · 0.7    = −0.2818
dL/dh₂ = −0.4025 · (−0.5) =  0.2013
```

*Hidden pre-activations.* Multiply by σ′(z₁,ⱼ) = hⱼ(1 − hⱼ):

```text
σ′(z₁,₁) = 0.5000 · 0.5000 = 0.2500      dL/dz₁,₁ = −0.2818 · 0.2500 = −0.0704
σ′(z₁,₂) = 0.3100 · 0.6900 = 0.2139      dL/dz₁,₂ =  0.2013 · 0.2139 =  0.0431
```

*First layer parameters.* z₁,ⱼ = Σᵢ xᵢ W₁[i, j] + b₁,ⱼ, so dL/dW₁[i, j] = xᵢ · dL/dz₁,ⱼ:

```text
dL/dW₁ = [[ 0.5·(−0.0704),  0.5·0.0431 ],   = [[−0.0352,  0.0215],
          [−1.0·(−0.0704), −1.0·0.0431 ]]      [ 0.0704, −0.0431]]
dL/db₁ = (−0.0704, 0.0431)
```

Read the signs. The loss wants ŷ larger (y = 1), so it wants z₂ larger: dL/dz₂ < 0. Hidden unit 1 has a positive outgoing weight, so the loss wants h₁ larger; unit 2 has a negative one, so it wants h₂ smaller. Gradient descent moves each weight against its gradient: W₁[0, 0] goes up (gradient −0.0352), W₁[1, 0] goes down (gradient +0.0704, because input 2 is negative), and so on.

**One step of gradient descent** with learning rate 1 (every parameter θ ← θ − dL/dθ) lowers the loss from 0.5150 to 0.3187. You will check this in code below.

### The general rules for a batch

Now a batch of N examples, X of shape (N, d), a hidden layer of width m with activation φ, and K output classes with softmax and the mean cross-entropy loss:

```text
Z₁ = X W₁ + b₁        (N, m)          P = softmax(Z₂)       (N, K), row-wise
H  = φ(Z₁)            (N, m)          L = −(1/N) Σₙ ln P[n, yₙ]
Z₂ = H W₂ + b₂        (N, K)
```

Write dA for the array of partial derivatives ∂L/∂A. It always has the same shape as A. The backward pass is:

```text
dZ₂ = (P − Y) / N                 Y is the one-hot label matrix
dW₂ = Hᵀ dZ₂                      db₂ = Σₙ dZ₂[n, :]   (sum over the batch)
dH  = dZ₂ W₂ᵀ
dZ₁ = dH ⊙ φ′(Z₁)                 ⊙ is elementwise multiplication
dW₁ = Xᵀ dZ₁                      db₁ = Σₙ dZ₁[n, :]
```

Each line comes from the chain rule written with indices.

- *Softmax with cross-entropy.* For one example with logits z and label y, L = −z_y + ln Σₖ exp(zₖ). Differentiating, ∂L/∂zₖ = −[k = y] + exp(zₖ)/Σⱼ exp(zⱼ) = pₖ − [k = y]. The mean over N adds the 1/N. This is the multi-class version of ŷ − y above.
- *A dense layer, Z = A W + b.* Entry by entry, Z[n, j] = Σᵢ A[n, i] W[i, j] + b[j]. W[i, j] appears in Z[n, j] for every n with coefficient A[n, i], so ∂L/∂W[i, j] = Σₙ dZ[n, j] A[n, i], which is (Aᵀ dZ)[i, j]. A[n, i] appears in Z[n, j] for every j with coefficient W[i, j], so dA = dZ Wᵀ. b[j] appears in every row with coefficient 1, so db sums dZ over the batch.
- *An elementwise activation, H = φ(Z).* Each H[n, j] depends only on Z[n, j], so dZ = dH ⊙ φ′(Z). For φ = ReLU, φ′(z) is 1 where z > 0 and 0 elsewhere; for tanh it is 1 − tanh²(z); for sigmoid, σ(z)(1 − σ(z)).

A trick to remember (and to check) the matrix forms: there is only one way to multiply the available arrays so that the shapes come out right. dW₂ must be (m, K) and is built from H (N, m) and dZ₂ (N, K), so it must be Hᵀ dZ₂.

**Why it is cheap.** The forward pass of a dense layer is one matrix product; the backward pass is two (dW = Aᵀ dZ and dA = dZ Wᵀ) of the same size. So one backward pass costs about twice one forward pass and gives *all* P gradients. Central finite differences need 2P forward passes. For the 2,410-parameter digit network below that is a factor of more than a thousand; for a billion-parameter model it is the difference between possible and impossible. Reverse-mode differentiation in general has this property: the gradient of a scalar costs a small constant multiple of the function itself, whatever the number of inputs ([Griewank and Walther 2008](#references)). The price is memory: every intermediate (Z₁, H, ...) must be kept from the forward pass until the backward pass uses it.

## Build it

The code lives in [`src/backprop_manual.py`](src/backprop_manual.py).

### Step 1: the forward pass of the worked example

```python
import numpy as np
from backprop_manual import (tiny_params, tiny_forward, tiny_backward, tiny_loss,
                             init_two_layer, forward, backward, numerical_gradient,
                             relative_error, train_two_layer, predict)

np.set_printoptions(precision=4, suppress=True)
p = tiny_params()
cache = tiny_forward(p)
for name, value in cache.items():
    print(f"{name:>5} = {np.round(value, 4)}")
```

Expected output:

```text
   z1 = [ 0.  -0.8]
    h = [0.5  0.31]
   z2 = 0.395
y_hat = 0.5975
 loss = 0.515
```

### Step 2: the backward pass

```python
grads = tiny_backward(p, cache)
for name in ["dz2", "dw2", "db2", "dh", "dz1", "dW1", "db1"]:
    print(f"{name:>3} = {np.round(grads[name], 4)}".replace("\n", "\n      "))
```

Expected output:

```text
dz2 = -0.4025
dw2 = [-0.2013 -0.1248]
db2 = -0.4025
 dh = [-0.2818  0.2013]
dz1 = [-0.0704  0.0431]
dW1 = [[-0.0352  0.0215]
       [ 0.0704 -0.0431]]
db1 = [-0.0704  0.0431]
```

Every number matches the hand calculation.

### Step 3: check with finite differences

The definition of a derivative gives an independent check: (L(θ + ε) − L(θ − ε)) / 2ε approaches dL/dθ as ε → 0, with error proportional to ε². `numerical_gradient` does this for each entry of an array.

```python
for name in ["W1", "b1", "w2"]:
    numeric = numerical_gradient(lambda: tiny_loss(p), p[name])
    print(f"d{name}: relative error {relative_error(numeric, grads['d' + name]):.1e}")
```

Expected output:

```text
dW1: relative error 6.5e-10
db1: relative error 6.5e-10
dw2: relative error 5.6e-11
```

Errors of 10⁻⁹ or smaller mean the analytic gradient is right (what remains is rounding in the finite difference itself); a bug typically shows up as 10⁻² or worse.

### Step 4: one gradient-descent step

```python
stepped = {k: v.copy() for k, v in p.items()}
for name in ["W1", "b1", "w2", "b2"]:
    stepped[name] = stepped[name] - 1.0 * grads["d" + name]
print(f"loss before: {tiny_loss(p):.4f}, after one step: {tiny_loss(stepped):.4f}")
```

Expected output:

```text
loss before: 0.5150, after one step: 0.3187
```

### Step 5: the batch version, checked

`forward` and `backward` implement the general rules above for a batch with softmax cross-entropy. Check them on random data with all three activations.

```python
rng = np.random.default_rng(0)
Xb, yb = rng.normal(size=(8, 5)), rng.integers(0, 3, size=8)
for act in ["sigmoid", "tanh", "relu"]:
    params = init_two_layer(5, 4, 3, seed=1)
    _, c = forward(params, Xb, yb, act)
    g = backward(params, c, act)
    worst = max(relative_error(numerical_gradient(lambda: forward(params, Xb, yb, act)[0], params[k]), g[k])
                for k in params)
    print(f"{act:>7}: worst relative error over W1, b1, W2, b2 = {worst:.1e}")
```

Expected output:

```text
sigmoid: worst relative error over W1, b1, W2, b2 = 1.0e-09
   tanh: worst relative error over W1, b1, W2, b2 = 5.1e-10
   relu: worst relative error over W1, b1, W2, b2 = 1.3e-09
```

### Step 6: train a digit classifier with hand-written backprop

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X_dig, y_dig = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X_dig / 16.0, y_dig, test_size=0.25,
                                          random_state=0, stratify=y_dig)
params, history = train_two_layer(X_tr, y_tr, n_hidden=32, lr=0.5, epochs=30, batch_size=64)
print("training loss, epochs 1, 10, 20, 30:", [round(history[i], 4) for i in (0, 9, 19, 29)])
print(f"test accuracy: {(predict(params, X_te) == y_te).mean():.3f}")
```

Expected output:

```text
training loss, epochs 1, 10, 20, 30: [0.9286, 0.1233, 0.0587, 0.0359]
test accuracy: 0.978
```

Each epoch shuffles the 1,347 training images and takes 21 steps on batches of 64 (the 3 left over are dropped, since a 3-image batch gives a very noisy step). Thirty epochs take about a second. Everything a framework does for this model you have now done by hand.

## Use it

PyTorch's `autograd` records the forward computation and runs the backward pass for you (you build such an engine in [8.4](../04-autograd-from-scratch/README.md)). Mark the parameters with `requires_grad=True`, compute the loss, call `.backward()`, and read `.grad`.

```python
import torch

t = {k: torch.tensor(v, dtype=torch.float64, requires_grad=k not in ("x", "y")) for k, v in p.items()}
z1 = t["x"] @ t["W1"] + t["b1"]
h = torch.sigmoid(z1)
y_hat = torch.sigmoid(h @ t["w2"] + t["b2"])
loss = torch.nn.functional.binary_cross_entropy(y_hat, t["y"])
loss.backward()

print(f"torch loss: {loss.item():.4f}")
for name in ["W1", "b1", "w2", "b2"]:
    same = np.allclose(t[name].grad.numpy(), grads["d" + name], atol=1e-12)
    print(f"d{name} torch == hand: {same}")
```

Expected output:

```text
torch loss: 0.5150
dW1 torch == hand: True
db1 torch == hand: True
dw2 torch == hand: True
db2 torch == hand: True
```

And the batch formulas against `torch.nn.functional.cross_entropy`, which fuses log-softmax and the mean negative log-likelihood:

```python
params = init_two_layer(64, 32, 10, seed=0)
Xs, ys = X_tr[:100], y_tr[:100]
_, c = forward(params, Xs, ys, "relu")
ours = backward(params, c, "relu")

tp = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
logits = torch.relu(torch.tensor(Xs) @ tp["W1"] + tp["b1"]) @ tp["W2"] + tp["b2"]
torch.nn.functional.cross_entropy(logits, torch.tensor(ys)).backward()
print("max |ours - torch| over all gradients:",
      f"{max(np.abs(ours[k] - tp[k].grad.numpy()).max() for k in params):.1e}")
```

Expected output:

```text
max |ours - torch| over all gradients: 4.2e-17
```

## Common mistakes

- **Forgetting the 1/N.** If the loss is a mean over the batch, so is the gradient. Leaving it out multiplies every gradient by the batch size, which looks like a learning rate that changes whenever the batch size does.
- **Not summing over the batch for the bias.** db has the shape of b, (n_out,). Using dZ itself (shape (N, n_out)) either crashes or broadcasts into nonsense; `dZ.sum(axis=0)` is right.
- **Using the activation's output where its input belongs, or the reverse.** σ′ is σ(z)(1 − σ(z)) in terms of the *output* h; ReLU′ needs the *input* z > 0. Keep both in the cache and use the right one.
- **Gradient-checking in float32 or with a bad ε.** In float32, rounding error of order 10⁻⁷/ε swamps the check. Check in float64 with ε around 10⁻⁶, and on a ReLU net avoid points where some z is within ε of 0, where the derivative jumps.
- **Overwriting cached values in place.** If the forward pass modifies Z₁ in place (for example a ReLU applied with `Z1[Z1 < 0] = 0`), the backward pass reads the modified array. PyTorch raises an error when the overwritten tensor was saved for the backward pass; NumPy never warns and silently gives wrong gradients.

## Summary

- Backprop is the chain rule applied from the loss backwards, reusing every intermediate: one backward pass, costing about twice a forward pass, gives every gradient.
- A sigmoid output with cross-entropy gives dL/dz = ŷ − y; softmax with cross-entropy gives (P − Y)/N for a batch mean.
- A dense layer Z = A W + b backpropagates as dW = Aᵀ dZ, dA = dZ Wᵀ, db = Σₙ dZ; an elementwise activation as dZ = dH ⊙ φ′(Z).
- Every gradient has the shape of the thing it differentiates; let the shapes tell you the formula.
- Always gradient-check new backward code with central differences in float64 (relative error around 10⁻⁸ or smaller is a pass).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Linnainmaa, S. (1976). Taylor expansion of the accumulated rounding error. *BIT Numerical Mathematics*, 16(2), 146–160. https://doi.org/10.1007/BF01931367
- Werbos, P. J. (1974). *Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences*. PhD thesis, Harvard University.
- Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
- Griewank, A., Walther, A. (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd ed. SIAM. https://doi.org/10.1137/1.9780898717761
- Deisenroth, M. P., Faisal, A. A., Ong, C. S. (2020). *Mathematics for Machine Learning*. Cambridge University Press. Section 5.6, "Backpropagation and Automatic Differentiation". https://mml-book.com
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 9, "Introduction to Artificial Neural Networks", section "The Multilayer Perceptron and Backpropagation".
