# 7.6 Hidden Markov models

> Track: **Deep** · Time: ~80 min · Prerequisites: [7.5 EM and Gaussian mixture models](../05-em-and-gaussian-mixtures/README.md), [7.4 Probabilistic graphical models](../04-probabilistic-graphical-models/README.md), [1.9 Dynamic programming](../../01-cs-foundations/09-dynamic-programming/README.md)
>
> You will be able to: define an HMM, compute the likelihood of a sequence with the forward algorithm, state posteriors with forward-backward, the most probable state path with Viterbi, and fit the parameters with Baum-Welch, all verified against brute-force enumeration of every path.

**Origin.** Leonard Baum and colleagues developed the statistical theory of hidden Markov models and the re-estimation algorithm now called Baum-Welch in the late 1960s ([Baum and Petrie 1966](#references); [Baum, Petrie, Soules and Weiss 1970](#references)). Andrew Viterbi published his decoding algorithm for convolutional codes in 1967 ([Viterbi 1967](#references)). Lawrence Rabiner's tutorial made HMMs the standard tool of speech recognition ([Rabiner 1989](#references)).

## Why this matters

Many signals are sequences driven by a state you cannot see: the phoneme being spoken behind an audio frame, the gene region behind a DNA letter, the regime (calm or volatile) behind a day's market return, the activity (walking, sitting) behind accelerometer readings. An HMM models the hidden state as a Markov chain and each observation as depending only on the current state. With three dynamic-programming algorithms you can then score a sequence, find the most likely hidden story, and learn the model from unlabelled data, all in time linear in the sequence length although the number of possible hidden stories is exponential. The same recursions reappear in conditional random fields, in the CTC loss for speech, and in state-space models such as the Kalman filter and Mamba ([9.13](../../09-architectures/13-state-space-models/README.md)).

## Intuition

A casino uses a fair die most of the time and secretly swaps in a loaded die that shows a six half the time. It switches rarely: from fair to loaded with probability 0.05 per roll, back with probability 0.10. You see only the rolls:

```text
3 1 6 5 6 1 1 2 4 3 ...
```

Questions you can ask: how likely is this sequence under the model? At roll 5, what is the probability the loaded die was in use? What is the single most likely sequence of dice? If you did not know the switching rates or the loaded die's bias, could you estimate them from the rolls alone?

Brute force considers every hidden sequence: 2¹⁰ = 1,024 for ten rolls, 2³⁰⁰ for three hundred. The trick is that the future depends on the past only through the current state. So you can summarize "everything so far" in one number per state and update it roll by roll. That summary is the forward variable.

## The idea, precisely

### The model

Hidden states z₁, ..., z_T take values in {1, ..., K}; observations x₁, ..., x_T take values in {1, ..., M}. The parameters are

```text
pi_i   = p(z_1 = i)                              initial distribution
A_ij   = p(z_{t+1} = j | z_t = i)                transition matrix (rows sum to 1)
B_i(k) = p(x_t = k | z_t = i)                    emission matrix (rows sum to 1)
```

and the joint distribution is the Bayesian network ([7.4](../04-probabilistic-graphical-models/README.md)) of a chain:

```text
p(z_{1:T}, x_{1:T}) = pi_{z_1} B_{z_1}(x_1) prod_{t=2}^{T} A_{z_{t-1} z_t} B_{z_t}(x_t).
```

```mermaid
flowchart LR
    z1((z1)) --> z2((z2)) --> z3((z3)) --> z4((...))
    z1 --> x1[x1]
    z2 --> x2[x2]
    z3 --> x3[x3]
```

By d-separation, given z_t the past (z_{1:t−1}, x_{1:t−1}) and the future (z_{t+1:T}, x_{t+1:T}) are independent. Every algorithm below rests on that.

### Evaluation: the forward algorithm

Define α_t(i) = p(x_{1:t}, z_t = i). Then α₁(i) = πᵢ Bᵢ(x₁) and

```text
alpha_t(j) = B_j(x_t) sum_i alpha_{t-1}(i) A_ij,          p(x_{1:T}) = sum_i alpha_T(i).
```

**Derivation.** Sum over the previous state and use the Markov structure: p(x_{1:t}, z_t = j) = Σᵢ p(x_{1:t−1}, z_{t−1} = i) p(z_t = j | z_{t−1} = i) p(x_t | z_t = j). The two conditional factors drop all other history because, given z_{t−1}, the state z_t is independent of the past, and given z_t, x_t is independent of everything else.

Each step is a vector-matrix product: O(K²) work, O(TK²) in total, against O(T·K^T) for enumeration.

**Scaling.** α_t is a joint probability of t observations, so it shrinks geometrically and underflows below 10⁻³⁰⁸ after a few hundred steps. Normalize at every step. Write the recursion on the normalized vector: ã_t(j) = B_j(x_t) Σᵢ α̂_{t−1}(i) Aᵢⱼ, c_t = Σⱼ ã_t(j), α̂_t = ã_t / c_t, so that α_t = α̂_t · Π_{s≤t} c_s. Then c_t = p(x_t | x_{1:t−1}), α̂_t(i) = p(z_t = i | x_{1:t}) (the **filtering** distribution), and

```text
log p(x_{1:T}) = sum_t log c_t.
```

### Smoothing: forward-backward

Define β_t(i) = p(x_{t+1:T} | z_t = i), with β_T(i) = 1 and

```text
beta_t(i) = sum_j A_ij B_j(x_{t+1}) beta_{t+1}(j).
```

The conditional independence of past and future given z_t gives the **posterior marginals** (smoothing distributions) and the pairwise posteriors needed for learning:

```text
gamma_t(i)  = p(z_t = i | x_{1:T})                 = alpha_t(i) beta_t(i) / p(x_{1:T})
xi_t(i, j)  = p(z_t = i, z_{t+1} = j | x_{1:T})    = alpha_t(i) A_ij B_j(x_{t+1}) beta_{t+1}(j) / p(x_{1:T})
```

With the scaled quantities, β̂_t = β_t / Π_{s>t} c_s, the formulas become γ_t = α̂_t β̂_t and ξ_t(i, j) = α̂_t(i) A_ij B_j(x_{t+1}) β̂_{t+1}(j) / c_{t+1}.

### Decoding: the Viterbi algorithm

The most probable path z* = argmax_z p(z | x) = argmax_z p(z, x) is found by the same recursion with the sum replaced by a max, in log space:

```text
delta_1(i) = log pi_i + log B_i(x_1)
delta_t(j) = log B_j(x_t) + max_i [ delta_{t-1}(i) + log A_ij ],     psi_t(j) = argmax_i [ ... ]
```

δ_t(j) is the log-probability of the best path that ends in state j at time t. The best final state is argmax_j δ_T(j); follow the back-pointers ψ to recover the path. This is dynamic programming ([1.9](../../01-cs-foundations/09-dynamic-programming/README.md)): the best path to (t, j) must extend a best path to some (t − 1, i).

Viterbi and **posterior decoding** (ẑ_t = argmax_i γ_t(i) for each t separately) answer different questions. Posterior decoding maximizes the expected number of correctly labelled positions; Viterbi maximizes the probability of the whole path being right. The posterior-decoded sequence can even be impossible (contain a transition with A_ij = 0); exercise 3 builds an example.

### Learning: Baum-Welch

Baum-Welch is EM ([7.5](../05-em-and-gaussian-mixtures/README.md)) with the hidden path as the latent variable. The E-step computes γ and ξ by forward-backward. The M-step maximizes the expected complete-data log-likelihood, which gives normalized expected counts:

```text
pi_i    = gamma_1(i)
A_ij    = sum_{t=1}^{T-1} xi_t(i, j)  /  sum_{t=1}^{T-1} gamma_t(i)       (expected i -> j transitions / expected visits to i)
B_i(k)  = sum_{t : x_t = k} gamma_t(i)  /  sum_{t=1}^{T} gamma_t(i)        (expected emissions of k from i / expected visits)
```

These are the MLEs you would compute if the states were observed, with counts replaced by their posterior expectations. As for every EM algorithm, the likelihood never decreases, and the algorithm can stop at a local optimum, so initialization matters.

## Build it

The code is in [`src/hmm_scratch.py`](src/hmm_scratch.py). Code uses 0-based time and symbols: die faces 1 to 6 are symbols 0 to 5.

### Step 1: the dishonest casino

This is the textbook example from [Durbin et al. 1998](#references). State 0 is the fair die, state 1 the loaded one.

```python
import itertools
import numpy as np
from scipy.special import logsumexp
from hmm_scratch import casino_hmm, sample

pi, A, B = casino_hmm()
print("A =\n", A)
print("B (loaded row) =", B[1])
rng = np.random.default_rng(0)
z, x = sample(pi, A, B, 10, rng)
print("hidden dice:", z)
print("rolls:      ", x + 1)
```

Expected output:

```text
A =
 [[0.95 0.05]
 [0.1  0.9 ]]
B (loaded row) = [0.1 0.1 0.1 0.1 0.1 0.5]
hidden dice: [1 0 0 0 0 0 0 0 0 0]
rolls:       [3 1 6 5 6 1 1 2 4 3]
```

### Step 2: brute force, the ground truth

For ten rolls there are 2¹⁰ = 1,024 hidden paths. Enumerate them all, compute log p(z, x) for each from the factorization, and derive everything from that list.

```python
def joint_log_prob(z, x):
    lp = np.log(pi[z[0]]) + np.log(B[z[0], x[0]])
    for t in range(1, len(x)):
        lp += np.log(A[z[t - 1], z[t]]) + np.log(B[z[t], x[t]])
    return lp


paths = list(itertools.product(range(2), repeat=len(x)))
logs = np.array([joint_log_prob(np.array(p), x) for p in paths])
bf_loglik = logsumexp(logs)                                     # log sum_z p(z, x)
bf_best = np.array(paths[int(np.argmax(logs))])
weights = np.exp(logs - bf_loglik)                              # p(z | x)
bf_gamma = np.zeros((len(x), 2))
for p, w in zip(paths, weights):
    bf_gamma[np.arange(len(x)), list(p)] += w
print(f"log p(x) by brute force: {bf_loglik:.6f}")
print("most probable path:", bf_best, f"log p(z*, x) = {logs.max():.6f}")
print("P(loaded) per roll:", np.round(bf_gamma[:, 1], 3))
```

Expected output:

```text
log p(x) by brute force: -18.321325
most probable path: [0 0 0 0 0 0 0 0 0 0] log p(z*, x) = -19.072382
P(loaded) per roll: [0.367 0.359 0.391 0.338 0.326 0.211 0.149 0.119 0.11  0.12 ]
```

The single best explanation is "fair the whole time", yet the posterior is far from certain: P(loaded) is about 0.33 to 0.39 over the first five rolls (two sixes among them), peaking on the first six at roll 3, and drops to 0.11 to 0.15 over the last four rolls, which contain no six. The hidden die really was loaded only at roll 1, which no method could detect from a single 3.

### Step 3: the forward algorithm

```python
def forward(pi, A, B, x):
    T, K = len(x), len(pi)
    alpha, c = np.empty((T, K)), np.empty(T)
    a = pi * B[:, x[0]]
    c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[:, x[t]]        # predict with A, then weight by the emission
        c[t] = a.sum(); alpha[t] = a / c[t]
    return alpha, c, np.log(c).sum()


alpha, c, ll = forward(pi, A, B, x)
print(f"forward log p(x) = {ll:.6f}   matches brute force: {np.isclose(ll, bf_loglik)}")
```

Expected output:

```text
forward log p(x) = -18.321325   matches brute force: True
```

Why the scaling? On a long sequence the unscaled α underflows:

```python
_, x_long = sample(pi, A, B, 2000, np.random.default_rng(1))
a = pi * B[:, x_long[0]]
for t in range(1, 2000):
    a = (a @ A) * B[:, x_long[t]]
    if a.sum() == 0.0:
        print(f"unscaled alpha underflows to exactly 0 at t = {t}")
        break
print(f"scaled forward: log p(x) = {forward(pi, A, B, x_long)[2]:.4f}")
```

Expected output:

```text
unscaled alpha underflows to exactly 0 at t = 428
scaled forward: log p(x) = -3480.5141
```

### Step 4: backward pass and posteriors

```python
def backward(A, B, x, c):
    T, K = len(x), A.shape[0]
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]
    return beta


beta = backward(A, B, x, c)
gamma = alpha * beta
print("gamma rows sum to 1:", np.allclose(gamma.sum(1), 1))
print("gamma matches brute force:", np.allclose(gamma, bf_gamma))
```

Expected output:

```text
gamma rows sum to 1: True
gamma matches brute force: True
```

### Step 5: Viterbi

```python
def viterbi(pi, A, B, x):
    T, K = len(x), len(pi)
    lA, lB = np.log(A), np.log(B)
    delta = np.log(pi) + lB[:, x[0]]
    back = np.zeros((T, K), dtype=int)
    for t in range(1, T):
        scores = delta[:, None] + lA                 # scores[i, j] = best path to i, then i -> j
        back[t] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + lB[:, x[t]]
    path = np.empty(T, dtype=int)
    path[-1] = delta.argmax()
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, delta.max()


vpath, vlog = viterbi(pi, A, B, x)
print("Viterbi path:", vpath, f"log p = {vlog:.6f}")
print("matches brute force:", np.array_equal(vpath, bf_best) and np.isclose(vlog, logs.max()))
```

Expected output:

```text
Viterbi path: [0 0 0 0 0 0 0 0 0 0] log p = -19.072382
matches brute force: True
```

Brute force checks all three algorithms on one short sequence; the tests in `tests/` repeat the comparison on random HMMs with three states. On a long sequence only the dynamic programs are feasible. How well do they recover the hidden dice?

```python
from hmm_scratch import posteriors

z_long, x_long = sample(pi, A, B, 2000, np.random.default_rng(1))
vpath_long, _ = viterbi(pi, A, B, x_long)
gamma_long, _, _ = posteriors(pi, A, B, x_long)
print(f"fraction of rolls with the loaded die: {z_long.mean():.3f}")
print(f"Viterbi accuracy:             {np.mean(vpath_long == z_long):.3f}")
print(f"posterior-decoding accuracy:  {np.mean(gamma_long.argmax(1) == z_long):.3f}")
```

Expected output:

```text
fraction of rolls with the loaded die: 0.343
Viterbi accuracy:             0.806
posterior-decoding accuracy:  0.835
```

Posterior decoding labels more individual rolls correctly, as it should: it maximizes exactly that. Neither can be perfect, because a short loaded run looks like ordinary luck.

### Step 6: Baum-Welch learns the casino from rolls alone

We hide the true parameters and start from a vague guess: sticky transitions and a second die only slightly biased towards six.

```python
from hmm_scratch import baum_welch, forward as forward_src

init = (np.array([0.5, 0.5]),
        np.array([[0.8, 0.2], [0.2, 0.8]]),
        np.vstack([np.full(6, 1 / 6), [0.15] * 5 + [0.25]]))
pi_hat, A_hat, B_hat, hist = baum_welch(x_long, K=2, M=6, n_iter=500, init=init, tol=1e-6)
print(f"iterations: {len(hist)},  log-likelihood {hist[0]:.2f} -> {hist[-1]:.2f}")
print("never decreased:", bool(np.all(np.diff(hist) >= -1e-8)))
print("A_hat =\n", np.round(A_hat, 3))
print("B_hat =\n", np.round(B_hat, 3))
print(f"log-likelihood of the true parameters: {forward_src(pi, A, B, x_long)[2]:.2f}")
```

Expected output:

```text
iterations: 100,  log-likelihood -3532.37 -> -3473.59
never decreased: True
A_hat =
 [[0.977 0.023]
 [0.057 0.943]]
B_hat =
 [[0.178 0.178 0.141 0.156 0.169 0.179]
 [0.093 0.095 0.105 0.116 0.091 0.5  ]]
log-likelihood of the true parameters: -3480.51
```

From 2,000 unlabelled rolls the model finds a fair die and a die that shows six with probability 0.500, matching the truth (to within sampling error: the estimate could equally have been 0.47 or 0.53). The switching rates come out at about half their true values (0.023 and 0.057 against 0.05 and 0.10). The sample contains 145 actual switches, but many loaded spells last only a few rolls and look like ordinary luck, so the best-fitting model explains the data with fewer, longer loaded spells. Its log-likelihood is slightly *higher* than that of the true parameters, which is normal: the MLE fits this particular sample, noise included, and more data would bring the rates closer. From a random start (`init=None`) the same data can stall in a poor local optimum for hundreds of iterations, so use a sensible initialization or several restarts, as for mixtures.

## Use it

The usual Python library is `hmmlearn` (not a dependency of this book). The optional snippet shows how the same model would be fitted there; `CategoricalHMM` is its class for discrete symbols.

```python
# no-run: optional, requires `pip install hmmlearn`
from hmmlearn import hmm
model = hmm.CategoricalHMM(n_components=2, n_iter=500, tol=1e-6, init_params="", params="ste")
model.startprob_, model.transmat_, model.emissionprob_ = init
model.fit(x_long.reshape(-1, 1))
print(model.transmat_, model.emissionprob_, model.score(x_long.reshape(-1, 1)))
```

Without extra libraries, NumPy can still check the forward algorithm independently. The likelihood is a product of matrices, p(x) = πᵀ D(x₁) A D(x₂) A ⋯ A D(x_T) 𝟏 with D(k) = diag(B₁(k), ..., B_K(k)), because each multiplication by A then D(x_t) is one forward step. We evaluate it with `numpy.linalg.multi_dot`.

```python
mats = [np.diag(B[:, x[0]])]
for t in range(1, len(x)):
    mats += [A, np.diag(B[:, x[t]])]
p_matrix = pi @ np.linalg.multi_dot(mats) @ np.ones(2)
print(f"matrix product: log p(x) = {np.log(p_matrix):.6f}, forward: {ll:.6f}, brute force: {bf_loglik:.6f}")
```

Expected output:

```text
matrix product: log p(x) = -18.321325, forward: -18.321325, brute force: -18.321325
```

## Common mistakes

- **Forgetting to scale (or to work in logs).** The unscaled forward variable underflows after a few hundred steps on even a two-state model. Scale every step, or use log-sum-exp.
- **Using Viterbi when you want per-position probabilities.** Viterbi gives one path and no uncertainty. For "probability that position t is in state i", use γ from forward-backward.
- **Normalizing A's columns.** Rows of A are distributions over the next state. Normalizing the wrong axis silently produces a model that is not a Markov chain.
- **Trusting one Baum-Welch run.** It is EM, so it is monotone but local. Initialize sensibly (domain knowledge, or a clustering of the observations) and restart.
- **Off-by-one in ξ.** There are T − 1 transitions; the denominator for A uses γ₁..γ_{T−1}, not all T.

## Summary

- An HMM is a Markov chain of hidden states with per-state emissions: p(z, x) = π_{z₁} B_{z₁}(x₁) Π_t A_{z_{t−1}z_t} B_{z_t}(x_t).
- Forward: α_t(j) = B_j(x_t) Σᵢ α_{t−1}(i) Aᵢⱼ gives p(x) in O(TK²); scale each step and add log c_t.
- Backward and smoothing: γ_t ∝ α_t β_t and ξ_t(i, j) ∝ α_t(i) Aᵢⱼ Bⱼ(x_{t+1}) β_{t+1}(j).
- Viterbi replaces the sum with a max and keeps back-pointers; posterior decoding maximizes per-position accuracy instead.
- Baum-Welch is EM: expected transition and emission counts from γ and ξ, normalized. Monotone, local.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Baum, L. E., Petrie, T. (1966). Statistical inference for probabilistic functions of finite state Markov chains. *The Annals of Mathematical Statistics*, 37(6), 1554–1563. https://doi.org/10.1214/aoms/1177699147
- Baum, L. E., Petrie, T., Soules, G., Weiss, N. (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. *The Annals of Mathematical Statistics*, 41(1), 164–171. https://doi.org/10.1214/aoms/1177697196
- Viterbi, A. J. (1967). Error bounds for convolutional codes and an asymptotically optimum decoding algorithm. *IEEE Transactions on Information Theory*, 13(2), 260–269. https://doi.org/10.1109/TIT.1967.1054010
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE*, 77(2), 257–286. https://doi.org/10.1109/5.18626
- Durbin, R., Eddy, S. R., Krogh, A., Mitchison, G. (1998). *Biological Sequence Analysis: Probabilistic Models of Proteins and Nucleic Acids*. Cambridge University Press. Chapter 3.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. Springer. Section 13.2.
- Murphy, K. P. (2023). *Probabilistic Machine Learning: Advanced Topics*. MIT Press. Chapter 9 (message passing; belief propagation on chains, which is HMM forward-backward). https://probml.github.io/pml-book/book2.html
