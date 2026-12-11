# 8.2 Multilayer perceptrons

> Track: **Core** · Time: ~60 min · Prerequisites: [8.1 The perceptron](../01-perceptron/README.md), [2.3 Matrices and linear maps](../../02-math-foundations/03-matrices-and-linear-maps/README.md)
>
> You will be able to: write the forward pass of a multilayer perceptron for a whole batch as matrix products, explain why the non-linearity is essential, build a network by hand that computes XOR or approximates a curve, and reproduce scikit-learn's `MLPClassifier` predictions from its weights.

**Origin.** Stacked layers of threshold units were studied from the 1960s, but Rumelhart, Hinton and Williams popularised training hidden layers with backpropagated gradients in 1986, showing that hidden units learn useful features (the method itself is older; see [8.3](../03-backpropagation-by-hand/README.md)) ([Rumelhart et al. 1986](#references)). In 1989 Cybenko, and independently Hornik, Stinchcombe and White, proved that one hidden layer is already enough to approximate any continuous function on a bounded region ([Cybenko 1989](#references); [Hornik et al. 1989](#references)).

## Why this matters

The multilayer perceptron (MLP) is the plainest deep network, and every modern architecture keeps one inside: the "feed-forward" block in each Transformer layer is a two-layer MLP applied to every token, and the classifier head on top of a CNN is an MLP. Its forward pass is three lines of matrix algebra. Getting those three lines exactly right (which axis is the batch, what shape W has, where the bias is broadcast, which non-linearity goes where) is most of the bug-hunting you will do in deep learning.

## Intuition

The perceptron in [8.1](../01-perceptron/README.md) failed on XOR because one line cannot separate {(0,1), (1,0)} from {(0,0), (1,1)}. Two lines can. XOR is "at least one input is on, and not both":

```text
XOR(x₁, x₂) = AND( OR(x₁, x₂), NAND(x₁, x₂) )
```

So use two units in a first layer, one computing OR and one computing NAND, and feed their outputs to a third unit computing AND:

```mermaid
flowchart LR
    x1((x₁)) --> h1["h₁ = OR<br/>step(x₁ + x₂ − 0.5)"]
    x2((x₂)) --> h1
    x1 --> h2["h₂ = NAND<br/>step(−x₁ − x₂ + 1.5)"]
    x2 --> h2
    h1 --> y["ŷ = AND<br/>step(h₁ + h₂ − 1.5)"]
    h2 --> y
```

The first layer moves the four points to new coordinates (h₁, h₂): (0,0) → (0,1), (0,1) → (1,1), (1,0) → (1,1), (1,1) → (1,0). In the new coordinates the two XOR-positive points have landed on the *same* spot, (1,1), and a single line separates it from the others. That is the whole idea of hidden layers: each layer re-describes the data so that the next layer's job is easier. The units in the middle are "hidden" because the training data never says what they should output.

## The idea, precisely

**One dense layer.** A layer with n_in inputs and n_out units has a weight matrix W of shape (n_in, n_out), a bias vector b of length n_out and an activation function φ applied elementwise. For a batch of N examples stacked as the rows of X (shape (N, n_in)):

```text
Z = X W + b        shape (N, n_out); b is added to every row ("broadcast")
H = φ(Z)           same shape
```

Row i of H is the layer's output for example i. Column j of W holds the weights of unit j: unit j is a perceptron-style unit with a smooth φ instead of the step.

**An MLP** of L layers repeats this, feeding each layer's output into the next:

```text
H⁽⁰⁾ = X
H⁽ˡ⁾ = φ( H⁽ˡ⁻¹⁾ W⁽ˡ⁾ + b⁽ˡ⁾ )      for l = 1, ..., L − 1   (hidden layers)
Ŷ    = ψ( H⁽ᴸ⁻¹⁾ W⁽ᴸ⁾ + b⁽ᴸ⁾ )                              (output layer)
```

The output activation ψ depends on the task: identity for regression, the sigmoid σ(z) = 1/(1 + e⁻ᶻ) for one binary label, and **softmax** for one of K classes:

```text
softmax(z)ₖ = exp(zₖ) / Σⱼ exp(zⱼ)
```

Softmax turns K real scores (called **logits**) into K positive numbers that sum to 1. Adding a constant c to every logit multiplies numerator and denominator by eᶜ, so the output is unchanged; implementations subtract max(z) first so that exp never overflows.

**Common hidden activations** (more in [8.7](../07-activations-and-initialization/README.md)):

| name | φ(z) | range |
| --- | --- | --- |
| sigmoid | 1 / (1 + e⁻ᶻ) | (0, 1) |
| tanh | (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ) | (−1, 1) |
| ReLU | max(0, z) | [0, ∞) |

Gradient-based training needs φ to have a useful derivative, which is why the step function was replaced: its derivative is 0 everywhere it exists, so it gives no signal about which way to move a weight.

**Why the non-linearity is essential.** Without φ, two layers compute (X W⁽¹⁾ + b⁽¹⁾) W⁽²⁾ + b⁽²⁾ = X (W⁽¹⁾W⁽²⁾) + (b⁽¹⁾W⁽²⁾ + b⁽²⁾), which is one layer with weights W⁽¹⁾W⁽²⁾ and bias b⁽¹⁾W⁽²⁾ + b⁽²⁾. By induction any stack of linear layers is a single linear layer, and so can never compute XOR. Depth only buys expressive power because of the non-linearity between layers.

**Counting parameters.** A dense layer has n_in · n_out weights plus n_out biases. A 64 → 32 → 10 network has 64·32 + 32 + 32·10 + 10 = 2,410 parameters.

**Universal approximation.** Let f be any continuous function on a closed bounded set K ⊂ ℝⁿ and ε > 0. Then there is a network with one hidden layer of sigmoid units and a linear output whose output is within ε of f at every point of K ([Cybenko 1989](#references)). The same holds for any non-polynomial continuous activation, including ReLU ([Leshno et al. 1993](#references)). Three things the theorem does *not* say:

1. how many hidden units are needed (it can be astronomically many);
2. that gradient descent will find those weights;
3. that the network will generalise beyond the training data.

Depth matters in practice for all three. There are functions that a deep network represents with a few units per layer but that any shallow network needs exponentially many units to approximate ([Telgarsky 2016](#references)).

For one input the construction is easy to see with ReLUs. The unit relu(x − t) is zero up to x = t and then rises with slope 1. A weighted sum of such units, one per "knot" t₀ < t₁ < ... , is a piecewise-linear function whose slope changes by the unit's output weight at each knot. Choose the weights so the pieces join the points (tᵢ, f(tᵢ)) and you have a network that draws a connect-the-dots version of f. More knots, smaller error.

## Build it

The code lives in [`src/mlp_numpy.py`](src/mlp_numpy.py).

### Step 1: XOR with hand-set weights

```python
import numpy as np
from mlp_numpy import mlp_forward, xor_network, relu_interpolant, init_mlp, count_parameters, softmax

X_bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Ws, bs = xor_network()
print("W1 =\n", Ws[0], "\nb1 =", bs[0])

hidden = mlp_forward(X_bits, Ws[:1], bs[:1], output="step")   # first layer only
print("hidden codes (h1, h2):\n", hidden)
print("XOR outputs:", mlp_forward(X_bits, Ws, bs, hidden="step", output="step").ravel())
```

Expected output:

```text
W1 =
 [[ 1. -1.]
 [ 1. -1.]] 
b1 = [-0.5  1.5]
hidden codes (h1, h2):
 [[0. 1.]
 [1. 1.]
 [1. 1.]
 [1. 0.]]
XOR outputs: [0. 1. 1. 0.]
```

The hidden codes are exactly the re-description from the Intuition section: both XOR-positive inputs map to (1, 1).

### Step 2: a batch forward pass, shape by shape

Here is the general function, run on random weights for a 64 → 32 → 10 network and a batch of 5 inputs. Printing shapes at every layer is the cheapest debugging habit in deep learning.

```python
rng = np.random.default_rng(0)
X = rng.normal(size=(5, 64))
Ws, bs = init_mlp([64, 32, 10], seed=0)

H = X
for l, (W, b) in enumerate(zip(Ws, bs), start=1):
    H_prev = H
    Z = H_prev @ W + b
    H = np.maximum(0, Z) if l < len(Ws) else softmax(Z)
    print(f"layer {l}: H_prev {H_prev.shape[0]}x{H_prev.shape[1]} @ W {W.shape} + b {b.shape} -> {Z.shape}")

probs = mlp_forward(X, Ws, bs, hidden="relu", output="softmax")
print("rows sum to 1:", np.allclose(probs.sum(axis=1), 1.0))
print("same as the loop:", np.allclose(probs, H))
print("parameters:", count_parameters([64, 32, 10]))
```

Expected output:

```text
layer 1: H_prev 5x64 @ W (64, 32) + b (32,) -> (5, 32)
layer 2: H_prev 5x32 @ W (32, 10) + b (10,) -> (5, 10)
rows sum to 1: True
same as the loop: True
parameters: 2410
```

### Step 3: remove the non-linearity and the depth disappears

```python
W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(3, 2))
b1, b2 = rng.normal(size=3), rng.normal(size=2)
Xs = rng.normal(size=(6, 4))

two_linear_layers = (Xs @ W1 + b1) @ W2 + b2
one_layer = Xs @ (W1 @ W2) + (b1 @ W2 + b2)
print("two linear layers == one layer:", np.allclose(two_linear_layers, one_layer))

with_relu = np.maximum(0, Xs @ W1 + b1) @ W2 + b2
print("with ReLU, still equal?", np.allclose(with_relu, one_layer))
```

Expected output:

```text
two linear layers == one layer: True
with ReLU, still equal? False
```

### Step 4: approximate a curve with one hidden layer

`relu_interpolant` builds the connect-the-dots network for sin(x) on [0, 2π]. Hidden unit i is relu(x − tᵢ); its output weight is the change of slope at tᵢ.

```python
x_grid = np.linspace(0, 2 * np.pi, 1001).reshape(-1, 1)
for n_hidden in [4, 8, 16, 32]:
    knots = np.linspace(0, 2 * np.pi, n_hidden + 1)
    Ws_sin, bs_sin = relu_interpolant(np.sin, knots)
    approx = mlp_forward(x_grid, Ws_sin, bs_sin, hidden="relu", output="identity").ravel()
    err = np.abs(approx - np.sin(x_grid.ravel())).max()
    print(f"{n_hidden:>2} hidden units: max error {err:.4f}")
```

Expected output:

```text
 4 hidden units: max error 0.2105
 8 hidden units: max error 0.0704
16 hidden units: max error 0.0188
32 hidden units: max error 0.0048
```

Once there are a few units, doubling them cuts the error by about four (0.0704 → 0.0188 → 0.0048). That matches the standard bound for linear interpolation, error ≤ h²·max|f″|/8 with knot spacing h: halving h quarters the bound. The theorem is real, but notice the price: this network is built from a formula, and it needs ever more units for ever smaller error even in one dimension. In d dimensions a grid of knots needs a number of units exponential in d, which is one reason we train networks instead of constructing them.

## Use it

scikit-learn's [`MLPClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html) stores its weights in `coefs_` (shapes (n_in, n_out), our convention) and `intercepts_`. Train it on the 8×8 digit images and recompute its probabilities with our forward pass.

```python
import warnings
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

X_dig, y_dig = load_digits(return_X_y=True)
X_dig = X_dig / 16.0                                  # pixels 0..16 -> 0..1
X_tr, X_te, y_tr, y_te = train_test_split(X_dig, y_dig, test_size=0.25, random_state=0, stratify=y_dig)

with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    clf = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", max_iter=300, random_state=0).fit(X_tr, y_tr)

print("layer shapes:", [W.shape for W in clf.coefs_])
ours = mlp_forward(X_te, clf.coefs_, clf.intercepts_, hidden="relu", output="softmax")
print("max |ours - sklearn| probability:", f"{np.abs(ours - clf.predict_proba(X_te)).max():.1e}")
print("same predicted classes:", (ours.argmax(axis=1) == clf.predict(X_te)).all())
print(f"test accuracy: {clf.score(X_te, y_te):.3f}")
```

Expected output (the accuracy may differ in the last digit with another scikit-learn version):

```text
layer shapes: [(64, 32), (32, 10)]
max |ours - sklearn| probability: 0.0e+00
same predicted classes: True
test accuracy: 0.973
```

The probabilities agree to the last bit (scikit-learn does the same float64 arithmetic): an MLP's forward pass really is nothing more than the three lines above. PyTorch stores a `nn.Linear` weight the other way round, with shape (n_out, n_in), and computes X Wᵀ + b. The same network there:

```python
import torch
from torch import nn

net = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
with torch.no_grad():
    for layer, W, b in zip([net[0], net[2]], clf.coefs_, clf.intercepts_):
        layer.weight.copy_(torch.tensor(W.T))      # transpose: (n_in, n_out) -> (n_out, n_in)
        layer.bias.copy_(torch.tensor(b))
    p_torch = torch.softmax(net(torch.tensor(X_te, dtype=torch.float32)), dim=1).numpy()
print("max |torch - sklearn|:", f"{np.abs(p_torch - clf.predict_proba(X_te)).max():.0e}")
```

Expected output (float32 rounding; the exact value may vary):

```text
max |torch - sklearn|: 4e-07
```

The difference is float32 rounding (PyTorch's default precision) against scikit-learn's float64.

## Common mistakes

- **Transposed weights.** scikit-learn and this chapter use W of shape (n_in, n_out); PyTorch's `nn.Linear.weight` is (n_out, n_in). Copying weights between conventions without `.T` either crashes or, for square layers, silently computes nonsense.
- **Forgetting the activation between layers.** `nn.Sequential(nn.Linear(64, 32), nn.Linear(32, 10))` is a linear model with extra steps. Check that every hidden `Linear` is followed by a non-linearity.
- **Softmax on the wrong axis.** For a batch of shape (N, K), softmax must normalise over the K classes (axis 1, `dim=1`). Normalising over the batch makes each class column sum to 1 instead; check with `probs.sum(axis=1)`.
- **Overflow in a hand-written softmax.** `np.exp(z) / np.exp(z).sum()` returns `nan` once a logit exceeds about 709 in float64 (about 88 in float32). Subtract the max first.
- **Reading universal approximation as a guarantee.** "One hidden layer can represent it" says nothing about the width needed, whether training will find it, or whether it will generalise.

## Summary

- A dense layer computes φ(X W + b) for a whole batch: X is (N, n_in), W is (n_in, n_out), b is broadcast over rows.
- An MLP chains such layers; the output activation is identity (regression), sigmoid (binary) or softmax (K classes).
- Without a non-linearity, any stack of linear layers collapses to one linear layer.
- Hidden layers re-describe the data so that the next layer's problem becomes linearly separable (XOR = AND(OR, NAND)).
- One hidden layer can approximate any continuous function on a bounded set, but possibly with enormous width; depth often makes the same function far cheaper.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Rumelhart, D. E., Hinton, G. E., Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature*, 323, 533–536. https://doi.org/10.1038/323533a0
- Cybenko, G. (1989). Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems*, 2(4), 303–314. https://doi.org/10.1007/BF02551274
- Hornik, K., Stinchcombe, M., White, H. (1989). Multilayer feedforward networks are universal approximators. *Neural Networks*, 2(5), 359–366. https://doi.org/10.1016/0893-6080(89)90020-8
- Leshno, M., Lin, V. Ya., Pinkus, A., Schocken, S. (1993). Multilayer feedforward networks with a nonpolynomial activation function can approximate any function. *Neural Networks*, 6(6), 861–867. https://doi.org/10.1016/S0893-6080(05)80131-5
- Telgarsky, M. (2016). Benefits of depth in neural networks. *Proceedings of the 29th Conference on Learning Theory (COLT)*, PMLR 49, 1517–1539. https://proceedings.mlr.press/v49/telgarsky16.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 9, "Introduction to Artificial Neural Networks".
- scikit-learn developers. `sklearn.neural_network.MLPClassifier`. https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
