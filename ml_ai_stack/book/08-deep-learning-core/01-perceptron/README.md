# 8.1 The perceptron and artificial neurons

> Track: **Core** · Time: ~60 min · Prerequisites: [2.2 Vectors](../../02-math-foundations/02-vectors/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [0.6 NumPy essentials](../../00-start-here/06-numpy-essentials/README.md)
>
> You will be able to: compute a threshold unit by hand, train it with the perceptron learning rule, prove why it converges on separable data and why it can never learn XOR, and reproduce scikit-learn's `Perceptron` weight for weight.

**Origin.** Warren McCulloch and Walter Pitts modelled a neuron as a binary threshold unit in 1943 ([McCulloch and Pitts 1943](#references)). Frank Rosenblatt, at the Cornell Aeronautical Laboratory, added a learning rule and published the perceptron in 1958 ([Rosenblatt 1958](#references)). Marvin Minsky and Seymour Papert's 1969 book *Perceptrons* proved sharp limits on what single-layer perceptrons can compute ([Minsky and Papert 1969](#references)).

## Why this matters

Every layer of every neural network in this book is a stack of the unit you build here: a weighted sum, plus a bias, passed through a non-linear function. If you understand one unit (what its weights mean geometrically, what it can and cannot separate, how an error moves its weights) you understand most of what a layer does. The perceptron's failure on XOR is also the cleanest argument for why networks need hidden layers, which is the subject of the [next chapter](../02-multilayer-perceptron/README.md).

## Intuition

A perceptron votes. It looks at a few numbers, multiplies each by a weight that says how much that number matters and in which direction, adds a bias, and says "yes" if the total is at least zero.

Take the logical AND of two bits. With weights (1, 1) and bias −1.5:

| x₁ | x₂ | 1·x₁ + 1·x₂ − 1.5 | output |
| --- | --- | --- | --- |
| 0 | 0 | −1.5 | 0 |
| 0 | 1 | −0.5 | 0 |
| 1 | 0 | −0.5 | 0 |
| 1 | 1 | 0.5 | 1 |

Change the bias to −0.5 and the same unit computes OR. The weights fix the *direction* the unit cares about; the bias fixes *how much* evidence it needs.

Geometrically, the set of points where w₁x₁ + w₂x₂ + b = 0 is a straight line. Everything on one side gets 1, everything on the other gets 0. In n dimensions the line becomes a hyperplane. So a perceptron can only separate classes that a hyperplane can separate. Data with this property is called **linearly separable**.

The unit is a cartoon of a nerve cell. A biological neuron has a **cell body** that holds the nucleus, branching **dendrites** that collect signals from other cells, and one long **axon** that carries the cell's output to its endings. The cell-to-cell contacts are **synapses**: when an axon ending is active it releases chemical messengers that excite or inhibit the receiving cell, with a strength that differs from synapse to synapse. If the combined input pushes the receiving cell's electrical potential past a threshold, the cell fires an **action potential**, an all-or-nothing spike that travels down its axon; it either fires or it does not, and a stronger input shows up as more spikes per second, not bigger ones. Neurons are wired into networks, and in the cortex they sit in layers that pass signals from one to the next. McCulloch and Pitts (1943) turned this picture into a logic unit: binary inputs, excitatory or inhibitory connections, a threshold. The perceptron's weights play the role of synaptic strengths, the sum plays the role of the cell's pooled input, and the threshold is the firing threshold. The analogy stops there. Real neurons communicate with spike timing and rates over time, not one number per step; their dendrites do computation of their own; there are many kinds of neuron; and, as far as is known, the brain has no mechanism that sends exact error gradients backwards through its connections, which is what the training in this part does. Treat the biology as the origin of the idea, not as a guide to how to build or train networks.

Learning is error-driven. When the unit says 0 but the answer is 1, add the input to the weights: next time the same input produces a bigger total. When it says 1 but the answer is 0, subtract the input. When it is right, do nothing.

## The idea, precisely

**The threshold unit.** For an input vector x ∈ ℝⁿ, a weight vector w ∈ ℝⁿ and a bias b ∈ ℝ, the unit computes

```text
z     = w · x + b = w₁x₁ + ... + wₙxₙ + b      (the pre-activation, or score)
ŷ     = step(z),   step(z) = 1 if z >= 0 else 0  (the Heaviside step)
```

The McCulloch–Pitts neuron had fixed weights chosen by hand. Rosenblatt's contribution was a rule that finds them from examples.

**The perceptron learning rule.** Go through the training examples (xᵢ, yᵢ) with yᵢ ∈ {0, 1} one at a time. For each, with learning rate η > 0:

```text
ŷ = step(w · xᵢ + b)
w ← w + η (yᵢ − ŷ) xᵢ
b ← b + η (yᵢ − ŷ)
```

The factor (yᵢ − ŷ) is 0 when the prediction is right, +1 when the unit missed a positive, and −1 when it fired on a negative. Repeat passes (epochs) over the data until an epoch has no mistakes.

**The ±1 form.** Many texts, and scikit-learn, write labels as yᵢ ∈ {−1, +1}. Then a mistake is yᵢ(w · xᵢ + b) ≤ 0, and the update is w ← w + η yᵢ xᵢ, b ← b + η yᵢ. This is the same rule except at a score of exactly 0, which the ±1 form always counts as a mistake. It is also stochastic gradient descent, with step η, on the **perceptron loss**

```text
L(w, b) = max(0, −y (w · x + b))
```

whose gradient with respect to w is −y x when the example is misclassified and 0 otherwise. (Logistic regression, from [6.5](../../06-classical-ml/05-logistic-regression/README.md), replaces this loss with a smooth one and the step with a sigmoid.)

**Folding the bias in.** Append a constant 1 to every input, x̃ = (x, 1), and the bias to the weights, w̃ = (w, b). Then z = w̃ · x̃ and the bias update is just the last coordinate of the weight update. Proofs use this form.

**Convergence theorem** ([Novikoff 1962](#references)). Suppose there is a unit vector u with yᵢ (u · x̃ᵢ) ≥ γ > 0 for every example (the data is separable with **margin** γ), and every ‖x̃ᵢ‖ ≤ R. Then, starting from w̃ = 0, the perceptron makes at most (R/γ)² mistakes, no matter how many passes or in which order.

The proof is four lines. Write w̃ₖ for the weights after the k-th mistake, so w̃ₖ = w̃ₖ₋₁ + y x̃ for the misclassified example (take η = 1 for now).

```text
1. Progress:  u · w̃ₖ = u · w̃ₖ₋₁ + y (u · x̃) >= u · w̃ₖ₋₁ + γ,   so  u · w̃ₖ >= kγ.
2. Growth:    ‖w̃ₖ‖² = ‖w̃ₖ₋₁‖² + 2y (w̃ₖ₋₁ · x̃) + ‖x̃‖² <= ‖w̃ₖ₋₁‖² + R²,
              because a mistake means y (w̃ₖ₋₁ · x̃) <= 0.   So  ‖w̃ₖ‖² <= kR².
3. Combine:   kγ <= u · w̃ₖ <= ‖w̃ₖ‖ <= √k R      (Cauchy–Schwarz, ‖u‖ = 1)
4. Hence      k <= (R/γ)².
```

The weights move toward u by at least γ per mistake but grow in length only like √k, so the angle to u must keep shrinking, and it cannot shrink forever. The bound does not depend on η: starting from zero, every weight vector is η times the η = 1 one, which has the same sign of every score, so the sequence of mistakes is identical (in exact arithmetic; [exercise 2](exercises.md) shows how floating-point rounding can break a tie at z = 0).

**The limit: XOR.** XOR outputs 1 when exactly one input is 1. Suppose a single unit computed it. Then

```text
(0,0) -> 0:  b < 0
(1,0) -> 1:  w₁ + b >= 0
(0,1) -> 1:  w₂ + b >= 0
(1,1) -> 0:  w₁ + w₂ + b < 0
```

Adding the middle two gives w₁ + w₂ + 2b ≥ 0, so w₁ + w₂ + b ≥ −b > 0, which contradicts the last line. No weights exist. On data that is not separable the convergence theorem says nothing, and in practice the weights cycle forever. Minsky and Papert proved much stronger versions of this for parity and connectedness on images, for perceptrons whose units each see only a limited part of the input. The way out, stacking units into layers, was known; how to *train* the hidden layers was not widely practical until backpropagation was popularised in the 1980s ([8.3](../03-backpropagation-by-hand/README.md)).

## Build it

The code lives in [`src/perceptron_scratch.py`](src/perceptron_scratch.py). We import it and look inside as we go.

### Step 1: one unit, hand-set weights

```python
import numpy as np
from perceptron_scratch import heaviside, Perceptron, sign_perceptron_epochs, mistake_bound

X_bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])

def unit(X, w, b):
    return heaviside(X @ np.asarray(w) + b)

print("AND:", unit(X_bits, [1, 1], -1.5))
print("OR: ", unit(X_bits, [1, 1], -0.5))
print("NOT x1:", unit(X_bits, [-1, 0], 0.5))
```

Expected output:

```text
AND: [0 0 0 1]
OR:  [0 1 1 1]
NOT x1: [1 1 0 0]
```

### Step 2: learn AND from data, one update at a time

Start at w = (0, 0), b = 0, with η = 1, and go through the four examples in order. The first epoch by hand:

| example | z = w·x + b | ŷ | y | y − ŷ | new w | new b |
| --- | --- | --- | --- | --- | --- | --- |
| (0,0) | 0 | 1 | 0 | −1 | (0, 0) | −1 |
| (0,1) | −1 | 0 | 0 | 0 | (0, 0) | −1 |
| (1,0) | −1 | 0 | 0 | 0 | (0, 0) | −1 |
| (1,1) | −1 | 0 | 1 | +1 | (1, 1) | 0 |

The first example taught the bias to be negative (an all-zero input should not fire). The last taught both weights to be positive. Now let the code run every epoch:

```python
y_and = np.array([0, 0, 0, 1])
p = Perceptron(n_features=2, lr=1.0).fit(X_bits, y_and)
print("weights:", p.w, "bias:", p.b)
print("mistakes per epoch:", p.mistakes_per_epoch)
print("predictions:", p.predict(X_bits))
```

Expected output:

```text
weights: [2. 1.] bias: -3.0
mistakes per epoch: [2, 3, 3, 2, 1, 0]
predictions: [0 0 0 1]
```

Eleven mistakes, then a clean epoch, and training stops. The answer (2, 1, −3) differs from our hand-set (1, 1, −1.5): many hyperplanes separate the data, and the perceptron stops at the first one it finds. It does not look for the best one. That is the job of a margin-maximising method such as the support vector machine.

### Step 3: a real dataset

The iris dataset's setosa flowers are separable from the other two species by petal length and width.

```python
from sklearn.datasets import load_iris

X_iris, species = load_iris(return_X_y=True)
X_iris = X_iris[:, 2:4]                 # petal length, petal width (cm)
y_setosa = (species == 0).astype(int)

p_iris = Perceptron(n_features=2).fit(X_iris, y_setosa)
print("w =", p_iris.w, " b =", p_iris.b)
print("mistakes per epoch:", p_iris.mistakes_per_epoch)
print("training accuracy:", (p_iris.predict(X_iris) == y_setosa).mean())
```

Expected output:

```text
w = [-0.6 -0.8]  b = 2.0
mistakes per epoch: [1, 3, 0]
training accuracy: 1.0
```

Read the weights: both are negative, so longer and wider petals push the score below zero, toward "not setosa". The boundary is the line −0.6·length − 0.8·width + 2 = 0.

### Step 4: check the convergence bound

Novikoff's theorem promises at most (R/γ)² mistakes for *any* separator u. The trained weights are one separator, so we can plug them in.

```python
y_pm = 2 * y_setosa - 1                 # labels in {-1, +1}
bound = mistake_bound(X_iris, y_pm, p_iris.w, p_iris.b)
print(f"total mistakes: {sum(p_iris.mistakes_per_epoch)}, bound (R/gamma)^2: {bound:.0f}")
```

Expected output:

```text
total mistakes: 4, bound (R/gamma)^2: 924
```

The bound holds, with a lot of room. It is loose because this separator passes close to some points (small γ); the best possible separator would give a smaller bound. The theorem's value is that a finite bound exists at all, and that it depends on the geometry of the data (R and γ), not on the number of examples.

### Step 5: watch it fail on XOR

```python
y_xor = np.array([0, 1, 1, 0])
p_xor = Perceptron(n_features=2).fit(X_bits, y_xor, max_epochs=8)
print("mistakes per epoch:", p_xor.mistakes_per_epoch)
print("predictions:", p_xor.predict(X_bits), "targets:", y_xor)
```

Expected output:

```text
mistakes per epoch: [3, 3, 4, 4, 4, 4, 4, 4]
predictions: [1 1 0 0] targets: [0 1 1 0]
```

Every epoch after the second makes four mistakes. The weights cycle through the same few values forever, exactly as the XOR proof predicts.

## Use it

scikit-learn's [`Perceptron`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Perceptron.html) implements the ±1 form with SGD. With no shuffling, learning rate 1 and no early stopping (`tol=None`), it performs exactly the updates of our `sign_perceptron_epochs`.

```python
import warnings
from sklearn.linear_model import Perceptron as SkPerceptron
from sklearn.exceptions import ConvergenceWarning

for epochs in [1, 2, 5]:
    w_ours, b_ours = sign_perceptron_epochs(X_iris, y_pm, epochs=epochs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        sk = SkPerceptron(max_iter=epochs, tol=None, shuffle=False, eta0=1.0).fit(X_iris, y_setosa)
    same = np.allclose(sk.coef_[0], w_ours) and np.isclose(sk.intercept_[0], b_ours)
    print(f"epochs={epochs}: ours w={w_ours}, b={b_ours}; sklearn w={sk.coef_[0]}, b={sk.intercept_[0]}; same={same}")
```

Expected output:

```text
epochs=1: ours w=[-3.3 -1.2], b=0.0; sklearn w=[-3.3 -1.2], b=0.0; same=True
epochs=2: ours w=[-0.5 -0.8], b=2.0; sklearn w=[-0.5 -0.8], b=2.0; same=True
epochs=5: ours w=[-0.5 -0.8], b=2.0; sklearn w=[-0.5 -0.8], b=2.0; same=True
```

The ±1 form stops at (−0.5, −0.8, 2) instead of our (−0.6, −0.8, 2) because of the very first update. The first flower is a setosa and, with zero weights, gets a score of exactly 0: the 0/1 rule calls that a correct "yes" and does nothing, the ±1 rule calls it a mistake and updates. From then on the two runs differ. Both are valid separators. In practice you would use scikit-learn's defaults (`shuffle=True`, early stopping), or more often logistic regression, which gives probabilities and a unique answer.

## Common mistakes

- **Expecting a unique or a "best" answer.** The perceptron stops at the first separator it meets. Different example orders give different weights. If you need a large margin, use an SVM; if you need probabilities, use logistic regression.
- **Running it on non-separable data and waiting.** Without separability the rule never settles, and the final weights depend on where you stopped. Cap the epochs, or use the *pocket* or *averaged* perceptron variants, which keep the best or the average weight vector.
- **Forgetting the bias.** Without b, the boundary must pass through the origin. AND, for instance, then becomes impossible: (0, 0) gives z = 0, which the step maps to 1.
- **Unscaled features.** The update adds raw inputs to the weights. A feature measured in thousands dominates every update and slows convergence; standardise first.
- **Mixing label conventions.** The 0/1 rule with y ∈ {−1, +1} gives errors of −2, −1, 0 or +1: a correctly rejected negative (y = −1, ŷ = 0) still triggers an update of −x, and misses are scaled unevenly. Check which form your code expects.

## Summary

- A threshold unit computes step(w · x + b): a hyperplane splits the input space into a "1" side and a "0" side.
- Perceptron rule: w ← w + η (y − ŷ) x, b ← b + η (y − ŷ). It changes the weights only on mistakes. It is SGD on the loss max(0, −y(w·x + b)).
- On data separable with margin γ inside a ball of radius R, it makes at most (R/γ)² mistakes (Novikoff), independent of η and of the dataset size.
- No single unit can compute XOR; the four inequalities contradict. Non-linearly-separable problems need hidden layers.
- scikit-learn's `Perceptron(shuffle=False, eta0=1, tol=None)` reproduces the ±1 rule exactly.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- McCulloch, W. S., Pitts, W. (1943). A logical calculus of the ideas immanent in nervous activity. *Bulletin of Mathematical Biophysics*, 5, 115–133. https://doi.org/10.1007/BF02478259
- Rosenblatt, F. (1958). The perceptron: A probabilistic model for information storage and organization in the brain. *Psychological Review*, 65(6), 386–408. https://doi.org/10.1037/h0042519
- Novikoff, A. B. J. (1962). On convergence proofs on perceptrons. *Proceedings of the Symposium on the Mathematical Theory of Automata*, Vol. 12, 615–622. Polytechnic Institute of Brooklyn.
- Minsky, M., Papert, S. (1969). *Perceptrons: An Introduction to Computational Geometry*. MIT Press.
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*. O'Reilly. Chapter 9, "Introduction to Artificial Neural Networks" (the biological neuron and its artificial counterpart).
- scikit-learn developers. `sklearn.linear_model.Perceptron`. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Perceptron.html
