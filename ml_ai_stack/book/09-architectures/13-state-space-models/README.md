# 9.13 State-space models and Mamba

> Track: **Deep** · Time: ~80 min · Prerequisites: [9.3 RNNs and LSTMs](../03-rnns-and-lstms/README.md), [9.5 Transformer from scratch](../05-transformer-from-scratch/README.md), [2.7 Eigenvalues and eigenvectors](../../02-math-foundations/07-eigenvalues-and-eigenvectors/README.md)
>
> You will be able to: discretize a continuous linear system with zero-order hold, show that its recurrent view and its convolutional view give the same outputs (and test it), build a diagonal SSM layer trained through the convolution, and explain what S4 and Mamba add: structured initialization, and input-dependent "selective" parameters computed with a parallel scan.

**Origin.** State-space models come from control theory; Kalman (1960) made them the standard tool for tracking. Their use as sequence layers in deep learning starts with HiPPO ([Gu et al. 2020](#references)), a way to choose the state matrix so the state remembers the history of the input, and the S4 layer ([Gu, Goel and Ré 2022](#references)), which made that practical. Mamba ([Gu and Dao 2023](#references)) made the parameters depend on the input.

## Why this matters

Self-attention ([9.4](../04-attention/README.md)) compares every token with every other, so its cost grows with the square of the sequence length L, and a generating Transformer keeps a key-value cache that grows with L. A recurrent network has constant memory per step but trains one step at a time and forgets. State-space models (SSMs) are linear recurrences that can be computed two ways: as a recurrence, one step at a time with a fixed-size state (cheap generation), or as a convolution over the whole sequence at once (fast, parallel training). Mamba-style models and hybrids that mix SSM and attention layers are one of the main alternatives to pure Transformers for long sequences. Knowing the two views tells you what these models can and cannot do.

## Intuition

Think of a bathtub with several compartments. Input water u(t) is poured in, each compartment leaks into the others according to a fixed rule, and you read one number y(t) off a mix of the compartment levels. The levels together are the **state**. Because the rules are linear and fixed, two things are true:

- You can follow the process step by step: new state = (leak rule applied to the old state) + (pour). That is the **recurrent view**.
- Or you can ask what the output would be at time t if a single drop had fallen k steps ago, for each k. That list of numbers is the **impulse response** or **kernel**. By linearity the output at time t is the sum, over past inputs, of input times the kernel at its age. That is the **convolutional view**.

Same system, same outputs, two algorithms. The step size Δ is how often you look; the leak rates decide how long a drop is remembered.

## The idea, precisely

**Continuous system.** For an input signal u(t), a state x(t) in R^N and an output y(t):

```text
x'(t) = A x(t) + B u(t)
y(t)  = C x(t) + D u(t)
```

A is N×N, B is N×1, C is 1×N and D a scalar. (For many input channels you use one such system per channel.) When every eigenvalue of A has negative real part, the system is stable: old inputs fade.

**Discretization.** A sequence model sees samples u_1, u_2, ... taken every Δ time units. Assume u is constant between samples (a **zero-order hold**, ZOH). Solving the ODE exactly over one interval gives

```text
x_k = Ā x_{k-1} + B̄ u_k,      y_k = C x_k + D u_k
Ā = exp(Δ A),     B̄ = A⁻¹ (exp(Δ A) − I) B
```

The formula for B̄ follows from the variation-of-constants formula: x(Δ) = exp(ΔA) x(0) + ∫₀^Δ exp((Δ − s) A) ds · B u, and the integral equals A⁻¹(exp(ΔA) − I) when A is invertible. Other rules exist. Forward Euler gives Ā = I + ΔA, B̄ = ΔB, accurate only for small Δ and unstable if Δ is too large. The bilinear rule (Tustin) is Ā = (I − ΔA/2)⁻¹(I + ΔA/2), B̄ = (I − ΔA/2)⁻¹ ΔB; S4 uses it, and the Mamba paper states ZOH.

**The two views.** Starting from x₀ = 0 (no state before the sequence), unroll the recurrence:

```text
x_k = Σ_{j=0..k-1} Ā^j B̄ u_{k-j}      so      y_k = Σ_{j=0..k-1} (C Ā^j B̄) u_{k-j} + D u_k
```

That is a causal convolution y = K ∗ u (plus D u) with the kernel K_j = C Ā^j B̄ for j = 0, 1, 2, .... We index so that u_k contributes to x_k immediately, so the sum runs over j = 0..k−1. The kernel can be precomputed once for the whole length L and applied by FFT in O(L log L) instead of O(L²). Generation uses the recurrence: O(N²) per token for a dense A, O(N) for a diagonal one, with no growth in memory.

**Why not an ordinary RNN?** An RNN applies a nonlinearity at every step, h_k = tanh(W h_{k-1} + U u_k), which forces sequential evaluation. An SSM layer has no nonlinearity inside the recurrence, which is exactly what makes the convolution view and the parallel scan possible. The nonlinearity lives between layers (activations, gating, MLPs), and depth restores expressiveness. Backpropagation through time can also vanish or explode (see [9.3](../03-rnns-and-lstms/README.md)); for a stable A the powers Āʲ decay smoothly instead.

**HiPPO and S4.** Random stable A gives a system that forgets quickly. HiPPO (Gu et al. 2020) derives a specific A for which the state x(t) holds the coefficients of a polynomial approximation (in an orthogonal-polynomial basis) of the whole input history; the HiPPO-LegS variant uses Legendre polynomials and is the one S4 uses for initialization. In the form used by S4:

```text
A[n, k] = −sqrt((2n+1)(2k+1))  for n > k,      A[n, n] = −(n+1),      A[n, k] = 0 for n < k
B[n]    =  sqrt(2n+1)
```

A dense N×N matrix makes the kernel expensive to compute. S4's contribution is an algorithm that writes this matrix as a normal matrix plus a low-rank term and computes the kernel efficiently and stably. A follow-up (S4D; Gu et al. 2022) showed that a purely **diagonal** A, with a suitable initialization, works nearly as well and is much simpler. With diagonal A = diag(a_1..a_N), everything is elementwise: Ā_n = exp(Δ a_n), and

```text
K_j = Σ_n C_n B̄_n Ā_n^j
```

a sum of N geometric sequences, which we compute with one power table. We build exactly this below, with real negative a_n (S4D uses complex a_n for oscillating memory; the structure is the same).

**Selective SSMs (Mamba).** A linear time-invariant SSM applies the same rule to every token, so it cannot decide *what* to remember. Mamba (Gu and Dao 2023) makes Δ, B and C functions of the current input token (linear projections, with Δ passed through a softplus to keep it positive), while A stays input-independent and diagonal:

```text
Δ_t = softplus(w_Δ + Linear(u_t)),   B_t = Linear(u_t),   C_t = Linear(u_t)
h_t = exp(Δ_t A) ⊙ h_{t-1} + (Δ_t B_t) u_t,     y_t = C_t h_t
```

(In the paper's reference code B is discretized by the simple rule Δ B, not the full ZOH formula; we do the same.) The effect of Δ_t is easy to read: a large Δ_t makes exp(Δ_t A) ≈ 0 and lets the new token overwrite the state; a tiny Δ_t makes exp(Δ_t A) ≈ 1 and (Δ_t B_t) u_t ≈ 0, so the token is skipped and the state is kept. The cost is that the kernel is no longer one fixed sequence, so the convolution view is lost. Mamba instead computes the recurrence with a **parallel scan** inside a fused GPU kernel that keeps the expanded state in fast on-chip memory; the Mamba block wraps this layer with an input projection, a short causal convolution, and a gating branch, and stacks the blocks without attention or separate MLPs. The paper reports that Mamba matches or beats Transformers of the same size on language modelling in its experiments and generates with constant memory per token. A later paper (Dao and Gu 2024, Mamba-2) shows a close mathematical connection between a family of SSMs and attention variants.

**Parallel scan.** The recurrence h_t = a_t h_{t-1} + b_t looks sequential, but pairs compose associatively: applying (a₁, b₁) and then (a₂, b₂) equals the single step (a₂a₁, a₂b₁ + b₂). Any associative operation can be prefix-scanned in O(log L) parallel rounds; we implement the simple version, which does O(L log L) total work, whereas the work-efficient version does O(L).

## Build it

The code is in [`src/ssm_scratch.py`](src/ssm_scratch.py).

### Step 1: discretize a continuous system

We use a damped oscillator with N = 2 states: A = [[−1, 2], [−2, −1]] has eigenvalues −1 ± 2i, so the memory both rings and fades. First check the claim "ZOH is exact for piecewise-constant input" against a numerical ODE solver, then see Euler's error.

```python
import numpy as np
from scipy.integrate import solve_ivp

import ssm_scratch as ss

A = np.array([[-1.0, 2.0], [-2.0, -1.0]])
B = np.array([[1.0], [0.0]])
C = np.array([[1.0, 1.0]])
print("eigenvalues of A:", np.linalg.eigvals(A))

# an input that is constant on each of four intervals of length 0.5
levels, delta = [1.0, -2.0, 0.5, 3.0], 0.5
x = np.zeros(2)
for level in levels:
    x = solve_ivp(lambda t, x: A @ x + B[:, 0] * level, (0, delta), x, rtol=1e-11, atol=1e-13).y[:, -1]
abar, bbar = ss.discretize_zoh(A, B, delta)
xd = np.zeros((2, 1))
for level in levels:
    xd = abar @ xd + bbar * level
print("ODE solver state:", x.round(6))
print("ZOH state       :", xd[:, 0].round(6))

aeu, beu = ss.discretize_euler(A, B, delta)
xe = np.zeros((2, 1))
for level in levels:
    xe = aeu @ xe + beu * level
print("Euler state     :", xe[:, 0].round(6))
```

Expected output:

```text
eigenvalues of A: [-1.+2.j -1.-2.j]
ODE solver state: [ 1.16398  -0.412622]
ZOH state       : [ 1.16398  -0.412622]
Euler state     : [1.6875 0.875 ]
```

ZOH agrees with the ODE solver to the printed precision; Euler at Δ = 0.5 is far off. The reason is visible in the matrices: Euler's Ā = I + ΔA has eigenvalues 1 + Δ(−1 ± 2i) of modulus above 1 here, so it is not even stable.

### Step 2: the recurrent view

```python
delta = 0.1
abar, bbar = ss.discretize_zoh(A, B, delta)
rng = np.random.default_rng(0)
u = rng.standard_normal(64)
y_rec = ss.ssm_recurrent(abar, bbar, C, u, d=0.5)
print("first outputs:", y_rec[:4].round(4))
print("spectral radius of Abar:", np.abs(np.linalg.eigvals(abar)).max().round(4), "= exp(-delta) =", np.exp(-delta).round(4))
```

Expected output:

```text
first outputs: [ 0.0736 -0.0702  0.3712  0.0948]
spectral radius of Abar: 0.9048 = exp(-delta) = 0.9048
```

The eigenvalues of Ā are exp(Δλ) for the eigenvalues λ of A, so their modulus is exp(Δ Re λ) = exp(−0.1), below 1: stable.

### Step 3: the convolutional view, and the test

```python
K = ss.ssm_kernel(abar, bbar, C, 64)           # K_j = C Abar^j Bbar
y_conv = ss.causal_conv_direct(K, u) + 0.5 * u
y_fft = ss.causal_conv_fft(K, u) + 0.5 * u
print("kernel:", K[:5].round(4))
print("recurrent equals direct conv:", np.abs(y_rec - y_conv).max() < 1e-12)
print("recurrent equals FFT conv   :", np.abs(y_rec - y_fft).max() < 1e-12)
```

Expected output:

```text
kernel: [ 0.0852  0.0569  0.0311  0.0087 -0.0101]
recurrent equals direct conv: True
recurrent equals FFT conv   : True
```

Both views agree to rounding error. The recurrence needs 64 sequential steps. The FFT convolution is two forward transforms and one inverse, all parallel over the sequence.

### Step 4: a diagonal SSM layer you can train

`DiagonalSSM` holds H channels, each with N diagonal states. The parameter a = −exp(log_neg_a) is negative by construction, so the layer is stable at any parameter value; Δ is also parameterized in log space. The `forward` method uses the FFT convolution, `recurrent` uses the step-by-step recurrence. Initially A_n = −n (n = 1..N), a simple real-valued cousin of the S4D-Real initialization.

```python
import torch

torch.manual_seed(0)
layer = ss.DiagonalSSM(channels=3, state=8)
x = torch.randn(2, 50, 3)
print("conv view equals recurrence:", torch.allclose(layer(x), layer.recurrent(x), atol=1e-5))

# causality: changing the future does not change the past
x2 = x.clone()
x2[:, 30:] += 1.0
print("causal:", torch.allclose(layer(x)[:, :30], layer(x2)[:, :30], atol=1e-6))
```

Expected output:

```text
conv view equals recurrence: True
causal: True
```

Now teach it a filter. The target is the response of a system with two real poles, K*_j = 0.8·0.95^j − 0.5·0.7^j. This is system identification; the student has 8 states, more than needed. We train through the convolution view, which is how S4-style models are trained.

```python
torch.manual_seed(0)
j = torch.arange(64.0)
target_kernel = 0.8 * 0.95 ** j - 0.5 * 0.7 ** j

def teacher(u):  # causal convolution of (batch, L, 1) with the target kernel
    n = 128
    return torch.fft.irfft(torch.fft.rfft(target_kernel, n) * torch.fft.rfft(u.transpose(1, 2), n), n)[..., :64].transpose(1, 2)

student = ss.DiagonalSSM(channels=1, state=8, delta_range=(0.01, 0.5))
opt = torch.optim.Adam(student.parameters(), lr=0.02)
for step in range(400):
    u_batch = torch.randn(16, 64, 1)
    loss = ((student(u_batch) - teacher(u_batch)) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step in (0, 100, 200, 399):
        print(f"step {step:>3}  loss {loss.item():.5f}")
print("max kernel error:", round((student.kernel(64)[0] - target_kernel).abs().max().item(), 4))
print("recurrent view of the trained model still equals the conv view:",
      torch.allclose(student(u_batch), student.recurrent(u_batch), atol=1e-4))
```

Expected output:

```text
step   0  loss 3.86737
step 100  loss 0.05127
step 200  loss 0.00032
step 399  loss 0.00011
max kernel error: 0.0046
recurrent view of the trained model still equals the conv view: True
```

Train in parallel, deploy as a recurrence with constant memory: that is the central trick of the S4 family.

### Step 5: parallel scan and the selective SSM

The recurrence h_t = a_t h_{t-1} + b_t with arbitrary per-step a_t, b_t is what a selective SSM needs. We check that the log-depth scan equals the loop, then run the selective layer both ways.

```python
g = torch.Generator().manual_seed(0)
a_seq, b_seq = torch.rand(100, 3, generator=g), torch.randn(100, 3, generator=g)
seq = ss.linear_scan_sequential(a_seq, b_seq)
par = ss.linear_scan_parallel(a_seq, b_seq)
print("scan equals loop:", torch.allclose(seq, par, atol=1e-5), "| rounds for L=100:", int(np.ceil(np.log2(100))))

L, D, N = 37, 3, 4
u_t = torch.randn(L, D, generator=g)
delta_t = torch.rand(L, D, generator=g) + 0.01
a_neg = -torch.rand(D, N, generator=g) - 0.1
b_t, c_t = torch.randn(L, N, generator=g), torch.randn(L, N, generator=g)
y_loop = ss.selective_ssm(u_t, delta_t, a_neg, b_t, c_t)
y_scan = ss.selective_ssm(u_t, delta_t, a_neg, b_t, c_t, parallel=True)
print("selective SSM, loop vs scan:", torch.allclose(y_loop, y_scan, atol=1e-5), "| output shape", tuple(y_loop.shape))
```

Expected output:

```text
scan equals loop: True | rounds for L=100: 7
selective SSM, loop vs scan: True | output shape (37, 3)
```

### Step 6: what selectivity buys

Task: a stream of random values, some marked with a flag. At every step, output the most recent flagged value. This needs the model to ignore unflagged tokens and to overwrite on flagged ones, however long the gap. We set the parameters by hand, to show the mechanism, rather than train: one state, A = −1, Δ_t = 20 on flagged tokens and 10⁻⁶ on the others, B_t = 1/20 on flagged tokens (so Δ_t B_t = 1) and 0 on others, C = 1.

```python
g = torch.Generator().manual_seed(0)

def make_sequences(count, length=64, p_flag=0.1):
    u = torch.randn(count, length, generator=g)
    flag = (torch.rand(count, length, generator=g) < p_flag).float()
    flag[:, 0] = 1
    y, current = torch.empty_like(u), torch.zeros(count)
    for t in range(length):
        current = torch.where(flag[:, t] > 0, u[:, t], current)
        y[:, t] = current
    return u, flag, y

u_seq, flag, target = make_sequences(500)
outs = []
for s in range(len(u_seq)):
    delta_s = torch.where(flag[s] > 0, torch.tensor(20.0), torch.tensor(1e-6))[:, None]
    outs.append(ss.selective_ssm(u_seq[s][:, None], delta_s, -torch.ones(1, 1), (flag[s] / 20)[:, None], torch.ones(64, 1))[:, 0])
y_sel = torch.stack(outs)
print(f"selective SSM  mean squared error: {((y_sel - target) ** 2).mean():.2e}   (target power {(target ** 2).mean():.3f})")
```

Expected output:

```text
selective SSM  mean squared error: 1.30e-10   (target power 1.029)
```

Now give the best possible time-invariant competitor every advantage: a general causal linear filter, any kernel at all, not just an SSM kernel, on both the values and the flags, fitted by least squares.

```python
length = 64

def fir_features(u, flag):
    rows = []
    for t in range(length):
        row = torch.zeros(len(u), 2 * length)
        for k in range(t + 1):
            row[:, k] = u[:, t - k]
            row[:, length + k] = flag[:, t - k]
        rows.append(row)
    return torch.cat(rows)

w = torch.linalg.lstsq(fir_features(u_seq, flag), target.T.reshape(-1, 1)).solution
u_new, flag_new, target_new = make_sequences(300)
pred = (fir_features(u_new, flag_new) @ w)[:, 0]
print(f"best linear time-invariant filter, test mean squared error: {((pred - target_new.T.reshape(-1)) ** 2).mean():.3f}")
```

Expected output:

```text
best linear time-invariant filter, test mean squared error: 0.912
```

The time-invariant filter explains almost nothing: its output is a fixed linear combination of past inputs, and "the last value among those with a flag" is not a linear function of them. The selective model solves the task because its decay and its write depend on the token. This is the argument of the Mamba paper in miniature (it uses tasks like selective copying and induction heads); the hand-built parameters stand in for what the linear projections of Δ, B and C would learn.

## Use it

SciPy has the same two pieces. `cont2discrete` implements ZOH and bilinear discretization, and `dlsim` simulates a discrete state-space system.

```python
from scipy.signal import cont2discrete, dlsim

D0 = np.zeros((1, 1))
for method, mine in (("zoh", ss.discretize_zoh), ("bilinear", ss.discretize_bilinear)):
    ad, bd, *_ = cont2discrete((A, B, C, D0), 0.1, method=method)
    am, bm = mine(A, B, 0.1)
    print(f"{method:<9} matches scipy:", np.allclose(ad, am) and np.allclose(bd, bm))

# dlsim outputs y_k = C x_k from the state *before* u_k is applied, so
# our y_k = C Abar x_{k-1} + (C Bbar) u_k corresponds to C -> C Abar and D -> C Bbar.
_, y_scipy, _ = dlsim((abar, bbar, C @ abar, C @ bbar + 0.5, 0.1), u[:, None])
print("matches scipy.signal.dlsim:", np.allclose(y_scipy[:, 0], y_rec))
```

Expected output:

```text
zoh       matches scipy: True
bilinear  matches scipy: True
matches scipy.signal.dlsim: True
```

(The `+ 0.5` carries our feedthrough D = 0.5 from Step 2.) For real models, the original S4 and Mamba code (in separate public repositories) add fused CUDA kernels. They need a GPU, and we do not install them here.

## Common mistakes

- **Off-by-one between the two views.** Whether u_k reaches the state at step k or k+1 is a convention; the kernel then starts at C B̄ or at C Ā B̄. When your recurrence and convolution disagree by a shift, this is the cause. Test them against each other, as in Step 3.
- **Forgetting to discretize B.** Using Ā = exp(ΔA) with the continuous B changes the gain of the system by a factor that depends on Δ. Check the DC gain Σ_j K_j = C (I − Ā)⁻¹ B̄: for ZOH it equals −C A⁻¹ B, independent of Δ.
- **Euler with large steps.** Forward Euler needs |1 + Δλ| < 1; for a stable continuous system ZOH is stable for every Δ > 0. If your SSM blows up as Δ grows, check the discretization.
- **Unconstrained A.** If A is a free parameter, gradient steps can make an eigenvalue positive and the state explode. S4-style code parameterizes A through exp or similar so it stays negative.
- **Expecting one fixed kernel from Mamba.** Once Δ, B, C depend on the input, there is no single convolution kernel; the FFT trick does not apply and you need the scan.
- **Thinking a fixed-size state is free.** The state has N numbers per channel however long the sequence is. It cannot store arbitrary old tokens exactly, which is why tasks that require looking something up from far back are where SSMs are weakest compared with attention.

## Summary

- An SSM is x' = Ax + Bu, y = Cx + Du; zero-order hold gives Ā = exp(ΔA), B̄ = A⁻¹(exp(ΔA) − I)B, exact for piecewise-constant input.
- The recurrence x_k = Ā x_{k-1} + B̄ u_k and the convolution with K_j = C Ā^j B̄ give identical outputs: train with the convolution (FFT, parallel), generate with the recurrence (constant memory).
- Stability needs eigenvalues of A with negative real part; then eigenvalues of Ā are exp(Δλ) inside the unit circle. Δ sets the time scale of the memory.
- S4 initializes A from HiPPO so the state summarizes the whole history and computes the kernel efficiently; diagonal variants (S4D) are simpler and nearly as good.
- Mamba makes Δ, B, C depend on the input so the model can keep or overwrite its state per token; this loses the convolution view, so it uses a parallel scan, because h_t = a_t h_{t-1} + b_t composes associatively.
- A time-invariant linear filter cannot do input-dependent selection, a selective SSM can; the trade-off is a fixed-size state.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

1. Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. Journal of Basic Engineering 82(1), 35-45.
2. Gu, A., Dao, T., Ermon, S., Rudra, A., Ré, C. (2020). HiPPO: Recurrent memory with optimal polynomial projections. NeurIPS 2020. arXiv:2008.07669.
3. Gu, A., Goel, K., Ré, C. (2022). Efficiently modeling long sequences with structured state spaces. ICLR 2022. arXiv:2111.00396.
4. Gu, A., Goel, K., Gupta, A., Ré, C. (2022). On the parameterization and initialization of diagonal state space models. NeurIPS 2022. arXiv:2206.11893.
5. Gu, A., Dao, T. (2023). Mamba: Linear-time sequence modeling with selective state spaces. arXiv:2312.00752.
6. Dao, T., Gu, A. (2024). Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. ICML 2024. arXiv:2405.21060.
7. Blelloch, G. E. (1990). Prefix sums and their applications. Technical Report CMU-CS-90-190.
8. Hillis, W. D., Steele, G. L. (1986). Data parallel algorithms. Communications of the ACM 29(12), 1170-1183.
