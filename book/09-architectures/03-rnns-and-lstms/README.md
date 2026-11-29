# 9.3 RNNs and LSTMs

> Track: **Core** · Time: ~80 min · Prerequisites: [8.3 Backpropagation by hand](../../08-deep-learning-core/03-backpropagation-by-hand/README.md), [8.5 PyTorch essentials](../../08-deep-learning-core/05-pytorch-essentials/README.md), [2.11 The chain rule and Jacobians](../../02-math-foundations/11-chain-rule-and-jacobians/README.md)
>
> You will be able to: write RNN, LSTM and GRU cells in NumPy that match `torch.nn.RNNCell`, `LSTMCell` and `GRUCell` to 1e-12 with copied weights, implement backpropagation through time and check it against autograd, and measure why vanilla RNNs forget while LSTMs remember.

**Origin.** Recurrent networks with a hidden state fed back at every step were popularized by Elman ([Elman 1990](#references)), and trained with backpropagation through time ([Werbos 1990](#references)). [Hochreiter's 1991 thesis](#references) and [Bengio et al. (1994)](#references) showed that their gradients vanish over long gaps. The long short-term memory (LSTM) of [Hochreiter & Schmidhuber (1997)](#references) was designed to fix this; the forget gate was added by [Gers et al. (2000)](#references), and the simpler gated recurrent unit (GRU) came from [Cho et al. (2014)](#references).

## Why this matters

Text, audio, sensor logs and prices arrive as sequences of varying length, and the meaning of one element depends on what came before it. An MLP needs a fixed-size input; a CNN sees only a fixed window. A recurrent network reads one element at a time and carries a summary forward, so it handles any length with the same weights. From about 2014 to 2017 LSTMs were the standard model for machine translation and speech recognition. Transformers ([9.5](../05-transformer-from-scratch/README.md)) replaced them for most language tasks because they train in parallel over the sequence, but recurrence is back in modern state-space models ([9.13](../13-state-space-models/README.md)), and the vanishing-gradient analysis below explains why attention and residual connections were needed in the first place.

## Intuition

Keep a vector h, the **hidden state**, as the network's memory. At each step, mix the new input x_t with the old memory h_{t-1} and squash the result:

```text
h_t = tanh(W x_t + U h_{t-1} + b)
```

The same W, U and b are used at every step, like a convolution shares its kernel across positions.

A one-number example with W = 1, U = 0.5, b = 0, h_0 = 0, and the input sequence 1, 0, 0, 0:

| step t | x_t | h_t = tanh(x_t + 0.5·h_{t-1}) |
| --- | --- | --- |
| 1 | 1 | tanh(1) = 0.7616 |
| 2 | 0 | tanh(0.3808) = 0.3634 |
| 3 | 0 | tanh(0.1817) = 0.1797 |
| 4 | 0 | tanh(0.0898) = 0.0896 |

The memory of the first input roughly halves each step. That is the whole problem with plain RNNs in one table: information, and with it the gradient, fades geometrically with distance. Making U larger does not help for long: above 1 the state either saturates at ±1 (where tanh′ ≈ 0, so the gradient vanishes again) or, in the linear regime, the gradient explodes.

The LSTM adds a second vector, the **cell state** c, that is updated by *addition* instead of being squashed through a matrix every step. Gates, numbers between 0 and 1 produced by sigmoids, decide how much of the old cell to keep (forget gate f), how much new content to write (input gate i), and how much of the cell to expose as h (output gate o). If f stays near 1 and i near 0, the cell carries a value across hundreds of steps unchanged.

```mermaid
flowchart LR
    subgraph LSTM step
    direction LR
    XH["x_t, h_{t-1}"] --> F["f = σ(...)"]
    XH --> I["i = σ(...)"]
    XH --> G["g = tanh(...)"]
    XH --> O["o = σ(...)"]
    C0["c_{t-1}"] --> M1(("×"))
    F --> M1
    I --> M2(("×"))
    G --> M2
    M1 --> ADD(("+"))
    M2 --> ADD
    ADD --> C1["c_t"]
    C1 --> T["tanh"] --> M3(("×"))
    O --> M3
    M3 --> H1["h_t"]
    end
```

## The idea, precisely

We use PyTorch's conventions throughout so the code can be checked against it. Inputs are row vectors in a batch: x has shape (batch, I), h and c have shape (batch, H). Weights are stored as W_ih (G·H × I) and W_hh (G·H × H) with two bias vectors b_ih and b_hh, where G is the number of gate blocks stacked on top of each other.

**Elman RNN** (G = 1):

```text
h_t = tanh(x_t W_ihᵀ + b_ih + h_{t-1} W_hhᵀ + b_hh)
```

**LSTM** (G = 4, blocks in the order i, f, g, o). Let a = x_t W_ihᵀ + b_ih + h_{t-1} W_hhᵀ + b_hh and split a into four H-wide pieces:

```text
i = σ(a_i)    f = σ(a_f)    g = tanh(a_g)    o = σ(a_o)
c_t = f ⊙ c_{t-1} + i ⊙ g
h_t = o ⊙ tanh(c_t)
```

σ is the logistic sigmoid 1/(1 + e⁻ᵃ) and ⊙ is element-wise multiplication.

**GRU** (G = 3, blocks r, z, n), in PyTorch's form:

```text
r = σ(x W_irᵀ + b_ir + h W_hrᵀ + b_hr)            reset gate
z = σ(x W_izᵀ + b_iz + h W_hzᵀ + b_hz)            update gate
n = tanh(x W_inᵀ + b_in + r ⊙ (h W_hnᵀ + b_hn))   candidate
h_t = (1 − z) ⊙ n + z ⊙ h_{t-1}
```

The GRU merges cell and hidden state and uses one gate z to interpolate between keeping the old state and taking the candidate. Cho et al. applied r to h *before* the matrix product, `U(r ⊙ h)`; PyTorch (following cuDNN) applies it after, `r ⊙ (U h + b)`. The two variants behave similarly but are not numerically identical.

**Backpropagation through time (BPTT).** Unroll the recurrence into a T-layer feed-forward network with shared weights and apply the chain rule. For the Elman RNN with a_t the pre-activation (so h_t = tanh(a_t)), let δ_t = ∂L/∂h_t be the *total* gradient on h_t: the direct part from the loss at step t plus what flows back from step t + 1. Going backwards from t = T,

```text
δ_t      = ∂L_t/∂h_t + δ_{t+1}^{from future}
∂L/∂a_t  = δ_t ⊙ (1 − h_t²)                  since d tanh(a)/da = 1 − tanh(a)²
∂L/∂W_ih += (∂L/∂a_t)ᵀ x_t                   (summed over the batch)
∂L/∂W_hh += (∂L/∂a_t)ᵀ h_{t-1}
∂L/∂b    += Σ_batch ∂L/∂a_t
δ_{t-1}^{from future} = (∂L/∂a_t) W_hh
```

The weights get one contribution per time step, because they are used at every step.

**Vanishing and exploding gradients.** The gradient from step T back to step 1 passes through T − 1 Jacobians ∂h_t/∂h_{t-1} = diag(1 − h_t²) W_hh. Its size behaves roughly like a product of T − 1 numbers, each about the size of W_hh times a tanh slope at most 1. If those factors are below 1, the gradient shrinks exponentially; above 1, it grows exponentially ([Bengio et al. 1994](#references); [Pascanu et al. 2013](#references)). Explosion is easy to treat: clip the gradient's norm. Vanishing is not, because a tiny gradient carries no signal about what to change.

**Why the LSTM fixes it.** Inside one step the gates depend on x_t and h_{t-1}, not on c_{t-1}, so

```text
∂c_t / ∂c_{t-1} = diag(f_t)
```

exactly (exercise 2 checks this with autograd). Along the cell state the gradient is multiplied by the forget gates, not by a weight matrix. A network that sets f ≈ 1 for the units that should remember keeps their gradient alive. Initializing the forget-gate bias to a positive value, so that f starts near 1, makes this the default ([Jozefowicz et al. 2015](#references)).

## Build it

The cells are in [`src/rnn_cells.py`](src/rnn_cells.py) and the experiments in [`src/sequence_memory.py`](src/sequence_memory.py).

### Step 1: an RNN cell, checked against PyTorch

The test that our formula is PyTorch's formula: create a `torch.nn.RNNCell`, copy its weights into NumPy, and compare outputs.

```python
import numpy as np
import torch
from torch import nn
from rnn_cells import rnn_cell, lstm_cell, gru_cell

def np_weights(m, suffix=""):
    return [getattr(m, n + suffix).detach().numpy() for n in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]

I, H, B = 5, 4, 3                        # input size, hidden size, batch
rng = np.random.default_rng(0)
x, h, c = rng.normal(size=(B, I)), rng.normal(size=(B, H)), rng.normal(size=(B, H))

torch.manual_seed(0)
cell = nn.RNNCell(I, H).double()
ref = cell(torch.tensor(x), torch.tensor(h)).detach().numpy()
ours = rnn_cell(x, h, *np_weights(cell))
print("RNNCell weight shapes:", [w.shape for w in np_weights(cell)])
print("max difference below 1e-12:", np.abs(ours - ref).max() < 1e-12)
```

```text
RNNCell weight shapes: [(4, 5), (4, 4), (4,), (4,)]
max difference below 1e-12: True
```

### Step 2: LSTM and GRU cells

```python
lstm = nn.LSTMCell(I, H).double()
h_ref, c_ref = lstm(torch.tensor(x), (torch.tensor(h), torch.tensor(c)))
h_new, c_new = lstm_cell(x, h, c, *np_weights(lstm))
print("LSTMCell W_ih shape:", np_weights(lstm)[0].shape, " (4 gates x 4 hidden, 5 inputs)")
print("LSTM h, c match:", np.allclose(h_new, h_ref.detach().numpy(), atol=1e-12),
      np.allclose(c_new, c_ref.detach().numpy(), atol=1e-12))

gru = nn.GRUCell(I, H).double()
ref = gru(torch.tensor(x), torch.tensor(h)).detach().numpy()
print("GRUCell W_ih shape:", np_weights(gru)[0].shape)
print("GRU h matches:", np.allclose(gru_cell(x, h, *np_weights(gru)), ref, atol=1e-12))
```

```text
LSTMCell W_ih shape: (16, 5)  (4 gates x 4 hidden, 5 inputs)
LSTM h, c match: True True
GRUCell W_ih shape: (12, 5)
GRU h matches: True
```

If you get the gate order wrong (for example i, f, o, g instead of i, f, g, o), the outputs disagree. That is exactly the kind of mistake this test catches.

### Step 3: unroll over a sequence

A recurrent *layer* (`nn.RNN`, `nn.LSTM`) is just the cell applied in a loop. By default PyTorch layers expect (T, batch, features); its weights carry the suffix `_l0` for layer 0.

```python
from rnn_cells import run_rnn

T = 6
xs = rng.normal(size=(T, B, I))
layer = nn.RNN(I, H).double()
out, h_last = layer(torch.tensor(xs), torch.tensor(h)[None])
hs = run_rnn(xs, h, *np_weights(layer, "_l0"))
print("all hidden states:", hs.shape, "match:", np.allclose(hs, out.detach().numpy(), atol=1e-12))
print("last output == final state:", np.allclose(hs[-1], h_last[0].detach().numpy()))
```

```text
all hidden states: (6, 3, 4) match: True
last output == final state: True
```

### Step 4: backpropagation through time

`rnn_bptt` implements the backward recursion from the formulas above. To test it, pick an arbitrary upstream gradient g_t for every hidden state, define L = Σ_t ⟨h_t, g_t⟩ (so ∂L/∂h_t = g_t directly), and let autograd compute the same gradients.

```python
from rnn_cells import rnn_bptt

g = rng.normal(size=(T, B, H))
h0 = torch.tensor(h, requires_grad=True)
out, _ = layer(torch.tensor(xs), h0[None])
(out * torch.tensor(g)).sum().backward()

ours = rnn_bptt(xs, h, *np_weights(layer, "_l0"), grad_hs=g)
pairs = {"W_ih": layer.weight_ih_l0.grad, "W_hh": layer.weight_hh_l0.grad,
         "b_ih": layer.bias_ih_l0.grad, "h0": h0.grad}
for name, ref in pairs.items():
    print(f"{name:5s} max difference below 1e-12:", np.abs(ours[name] - ref.numpy()).max() < 1e-12)
```

```text
W_ih  max difference below 1e-12: True
W_hh  max difference below 1e-12: True
b_ih  max difference below 1e-12: True
h0    max difference below 1e-12: True
```

The actual differences are around 1e-15, which is floating-point round-off in float64: the two computations agree.

### Step 5: watch the gradient vanish

`gradient_to_first_input(kind, T)` runs a freshly initialized layer of 32 units over T random inputs and measures how much the final state h_T depends on the first input, ‖∂(Σ h_T)/∂x_1‖.

```python
from sequence_memory import gradient_to_first_input

print(f"{'T':>4} {'RNN':>9} {'LSTM':>9} {'LSTM f-bias 2':>14} {'GRU':>9}")
for T_ in [1, 10, 30, 100]:
    vals = [gradient_to_first_input("rnn", T_), gradient_to_first_input("lstm", T_),
            gradient_to_first_input("lstm", T_, forget_bias=2.0), gradient_to_first_input("gru", T_)]
    print(f"{T_:4d} {vals[0]:9.1e} {vals[1]:9.1e} {vals[2]:14.1e} {vals[3]:9.1e}")
```

```text
   T       RNN      LSTM  LSTM f-bias 2       GRU
   1   2.6e+00   7.6e-01        7.6e-01   1.2e+00
  10   2.2e-03   8.4e-03        3.5e-01   1.1e-02
  30   1.7e-10   5.1e-07        1.2e-01   7.8e-07
 100   0.0e+00   6.3e-21        4.2e-03   4.2e-20
```

At initialization every model's gradient decays with distance, the RNN fastest: at T = 100 it underflows to exactly 0 in float32. Gating alone does not help much while the forget gate sits near σ(0) = 0.5, since 0.5 multiplied over 30 steps is about 1e-9. Setting the forget-gate bias to 2 (f ≈ σ(2) ≈ 0.88 at the start) keeps a usable gradient over 100 steps.

### Step 6: a memory task

Now train. Each example is a random sequence of tokens from {0, ..., 7}; the label is the **first** token, so the network must carry it to the end. Chance accuracy is 1/8 = 0.125. Each model has 32 hidden units and gets 1,000 Adam steps on fresh batches of 64, with gradient-norm clipping at 1.

```python
from sequence_memory import train_memory_task

print(f"{'length':>6} {'RNN':>6} {'LSTM':>6} {'LSTM f-bias 2':>14}")
for length in [5, 10, 30]:
    accs = [train_memory_task("rnn", length, steps=1000)[1],
            train_memory_task("lstm", length, steps=1000)[1],
            train_memory_task("lstm", length, steps=1000, forget_bias=2.0)[1]]
    print(f"{length:6d} {accs[0]:6.3f} {accs[1]:6.3f} {accs[2]:14.3f}")
```

```text
length    RNN   LSTM  LSTM f-bias 2
     5  1.000  1.000          1.000
    10  0.252  1.000          1.000
    30  0.117  0.129          1.000
```

This takes about 30 seconds; exact accuracies can vary slightly across machines. The table follows the gradients of step 5. The vanilla RNN already fails at length 10. The LSTM learns length 10 but stays at chance for length 30 within this budget, and the same LSTM with forget-gate bias 2 solves length 30. The architecture makes long memory *possible*; initialization decides whether gradient descent finds it in time.

## Use it

In practice you use `nn.LSTM` (or `nn.GRU`) on a whole batch of sequences. Three details matter: `batch_first=True` changes the layout to (batch, T, features); the layer returns all hidden states plus the final (h, c); and sequences of different lengths are padded to a common length, then **packed** so that padding steps are skipped.

```python
torch.manual_seed(0)
lstm_layer = nn.LSTM(input_size=3, hidden_size=4, num_layers=2, batch_first=True)
seqs = torch.randn(2, 5, 3)                       # 2 sequences, padded to length 5
lengths = torch.tensor([5, 2])                    # the second one really has 2 steps
seqs[1, 2:] = 0.0

out, (h_n, c_n) = lstm_layer(seqs)
print("out:", tuple(out.shape), " h_n:", tuple(h_n.shape), " (layers, batch, hidden)")

packed = nn.utils.rnn.pack_padded_sequence(seqs, lengths, batch_first=True, enforce_sorted=False)
_, (h_packed, _) = lstm_layer(packed)
true_last = lstm_layer(seqs[1:, :2])[1][0]        # run the short sequence alone, only its 2 real steps
print("packed final state == unpadded run:", torch.allclose(h_packed[:, 1], true_last[:, 0], atol=1e-6))
print("padded final state == unpadded run:", torch.allclose(h_n[:, 1], true_last[:, 0], atol=1e-6))
```

```text
out: (2, 5, 4)  h_n: (2, 2, 4)  (layers, batch, hidden)
packed final state == unpadded run: True
padded final state == unpadded run: False
```

Without packing, the "final" state of the short sequence is the state after three extra steps of zeros, which is wrong. Packing fixes it.

## Common mistakes

- **Gate order and layout.** PyTorch stacks LSTM gates as i, f, g, o and GRU gates as r, z, n; other libraries use other orders. When porting weights, test against the original with copied weights as in Step 2.
- **Wrong axis order.** `nn.LSTM` defaults to (T, batch, features). Passing (batch, T, features) without `batch_first=True` runs silently, treating batch as time.
- **Reading padded steps as real.** Taking `out[:, -1]` or `h_n` from padded sequences without packing (or without indexing each sequence's true last step) gives states polluted by padding.
- **No gradient clipping.** RNN losses can spike when gradients explode. `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` before `opt.step()` is cheap insurance.
- **Concluding "the LSTM cannot learn this".** As Step 6 shows, a default-initialized LSTM can sit at chance on a task it can solve. Check the forget-gate bias and the training budget before changing the model.

## Summary

- An RNN applies one cell with shared weights at every step: h_t = tanh(x_t W_ihᵀ + h_{t-1} W_hhᵀ + b).
- BPTT is ordinary backprop on the unrolled graph; each weight gets one gradient contribution per step.
- Gradients over long gaps are products of many Jacobians and vanish or explode exponentially; clip norms against explosion.
- LSTM: c_t = f ⊙ c_{t-1} + i ⊙ g, h_t = o ⊙ tanh(c_t). Since ∂c_t/∂c_{t-1} = diag(f_t), a forget gate near 1 preserves memory and gradient; a positive forget-gate bias helps.
- GRU: two gates, no separate cell, h_t = (1 − z) ⊙ n + z ⊙ h_{t-1}; similar quality to the LSTM with fewer parameters.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211. https://doi.org/10.1207/s15516709cog1402_1
- Werbos, P. J. (1990). Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10), 1550–1560. https://doi.org/10.1109/5.58337
- Hochreiter, S. (1991). *Untersuchungen zu dynamischen neuronalen Netzen*. Diploma thesis, Technische Universität München.
- Bengio, Y., Simard, P., Frasconi, P. (1994). Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166. https://doi.org/10.1109/72.279181
- Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Gers, F. A., Schmidhuber, J., Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation*, 12(10), 2451–2471. https://doi.org/10.1162/089976600300015015
- Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). Learning phrase representations using RNN encoder-decoder for statistical machine translation. *EMNLP 2014*. https://arxiv.org/abs/1406.1078
- Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training recurrent neural networks. *ICML 2013*. https://arxiv.org/abs/1211.5063
- Jozefowicz, R., Zaremba, W., Sutskever, I. (2015). An empirical exploration of recurrent network architectures. *ICML 2015*. https://proceedings.mlr.press/v37/jozefowicz15.html
- Géron, A. (2025). *Hands-On Machine Learning with Scikit-Learn and PyTorch*, O'Reilly. Chapter 13, "Processing Sequences Using RNNs and CNNs".
- PyTorch documentation: `torch.nn.LSTM` and `torch.nn.GRU` (equations and weight layout). https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
