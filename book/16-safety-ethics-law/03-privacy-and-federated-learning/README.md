# 16.3 Privacy, differential privacy, federated learning

> Track: **Deep** · Time: ~80 min · Prerequisites: [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md), [3.5 Common distributions](../../03-probability-and-statistics/05-common-distributions/README.md), [8.8 Optimizers](../../08-deep-learning-core/08-optimizers/README.md)
>
> You will be able to: state the definition of differential privacy, calibrate and empirically check the Laplace and Gaussian mechanisms, train a model with DP-SGD (per-example clipping plus noise) and track its privacy budget, run a membership-inference attack and see what it measures, and simulate federated averaging against centralized training.

**Origin.** Dwork, McSherry, Nissim and Smith (2006) defined differential privacy and the Laplace mechanism; Dwork, Kenthapadi, McSherry, Mironov and Naor (2006) added the relaxed (ε, δ) form. Abadi et al. (2016) applied it to deep learning as DP-SGD. Shokri et al. (2017) showed that membership in a training set can be inferred from a model's outputs. McMahan et al. (2017) introduced federated averaging ([references](#references)).

## Why this matters

A trained model is a compressed copy of its training data, and the copy is leaky. Carlini et al. (2021) extracted verbatim training sequences from GPT-2 by sampling from it. Shokri et al. (2017) built attackers that guess whether a given record was in a model's training set. Removing names does not fix this: Sweeney (2000), using 1990 US census data, estimated that about 87% of Americans were unique on the combination of 5-digit ZIP code, gender and date of birth, and Narayanan and Shmatikov (2008) re-identified users in the anonymised Netflix Prize data by matching against public IMDb ratings. Differential privacy is the one definition of privacy that gives a mathematical guarantee for the output of an algorithm, whatever other information an attacker holds. Federated learning is a different tool: it keeps raw data on the user's device, and by itself it gives no formal guarantee. This chapter builds both from scratch, checks the guarantees numerically, and says plainly what each one does not do.

## Intuition

Ask a classroom: "Have you ever cheated on a test?" Nobody will answer truthfully if the answer is recorded. **Randomized response** (Warner, 1965; the coin-flip version here is the common textbook "forced response" form) fixes this: each person flips a coin in private. On heads they answer truthfully. On tails they flip again and answer "yes" for heads and "no" for tails. Anyone who sees "yes" cannot tell whether it was truth or coin, so each person has deniability. Yet the analyst can still estimate the overall rate: a true "yes" is reported as "yes" with probability 3/4, a true "no" with probability 1/4.

The ratio 3 is the whole idea. Whatever the report, a "yes" person produces any given report with at most 3 times the probability that a "no" person does. Differential privacy generalises that bound from one yes/no answer to any algorithm: **changing one person's data may change the probability of any output by at most a factor e^ε**. The constant ε is the privacy loss; small ε means strong privacy. Here ε = ln 3 ≈ 1.1.

```mermaid
flowchart LR
    D["dataset D"] --> M["randomized algorithm M"]
    D2["D' = D with one<br/>record changed"] --> M2["same algorithm M"]
    M --> O["output distribution P(M(D) ∈ S)"]
    M2 --> O2["output distribution P(M(D') ∈ S)"]
    O -. "ratio at most e^ε (plus δ)" .- O2
```

## The idea, precisely

### Definition

Two datasets are **neighbours** if they differ in one person's record. In this chapter a record is added or removed, which is the convention of DP-SGD; for the toy queries below we say instead "one value changes by at most Δ", which is what the sensitivity measures. A randomized algorithm M is **(ε, δ)-differentially private** if for all neighbours D, D' and every set S of outputs:

```text
P[ M(D) ∈ S ]  ≤  e^ε · P[ M(D') ∈ S ] + δ
```

With δ = 0 it is **pure ε-DP**. Think of δ as a small probability that the guarantee fails; it should be far below 1 / (number of records). Three properties make DP usable:

- **Post-processing:** any function of M's output, computed without looking at the data again, is as private as M. Training a model on noisy statistics and then using the model costs no further privacy.
- **Composition:** running an (ε₁, δ₁) algorithm and an (ε₂, δ₂) algorithm on the same data is (ε₁ + ε₂, δ₁ + δ₂)-DP. Tighter accounting exists and is what makes DP-SGD practical (below).
- **Group privacy:** for groups of k records the guarantee degrades to roughly kε (for pure DP, at most kε).

The **sensitivity** of a query f is Δ = max |f(D) − f(D')| over neighbours (L1 norm for the Laplace mechanism, L2 for the Gaussian). A counting query has Δ = 1.

### The Laplace mechanism

Release f(D) + Lap(b), where Lap(b) has density (1/2b) e^(−|z|/b). The output densities for D and D' are p(x) ∝ e^(−|x − f(D)|/b) and p'(x) ∝ e^(−|x − f(D')|/b). By the triangle inequality |x − f(D')| − |x − f(D)| ≤ |f(D) − f(D')| ≤ Δ, so the density ratio is at most e^(Δ/b). Choosing **b = Δ / ε** makes it ε-DP (Dwork et al., 2006). The ratio is exactly e^ε for outputs outside the interval between f(D) and f(D'), so the bound is tight, which is what the empirical check below exploits.

### The Gaussian mechanism

Release f(D) + N(0, σ²) with Δ the L2 sensitivity. The **privacy loss** at an output x is the log-ratio ln p(x) / p'(x). With f(D) = 0 and f(D') = Δ, it equals (Δ² − 2xΔ) / (2σ²). When x is drawn from p it is itself Gaussian, with mean Δ² / (2σ²) and variance Δ² / σ². A Gaussian has unbounded tails, so the loss is sometimes large and pure ε-DP is impossible; that is where δ comes from. The exact trade-off is (Balle and Wang, 2018, Theorem 8, with Φ the standard normal CDF):

```text
δ(ε) = Φ( Δ/(2σ) − εσ/Δ )  −  e^ε · Φ( −Δ/(2σ) − εσ/Δ )
```

The classic textbook calibration (Dwork and Roth, 2014, Appendix A) is the simpler but looser sufficient condition **σ ≥ Δ · sqrt(2 ln(1.25/δ)) / ε for 0 < ε < 1**.

### DP-SGD

To train with DP you must bound each record's influence on every update, then hide it in noise. Abadi et al. (2016) do this per step t:

1. Sample a lot of examples: each example joins independently with probability q (**Poisson sampling**), so the expected lot size is L = qN.
2. Compute each example's gradient g_i separately.
3. **Clip**: g_i ← g_i · min(1, C / ‖g_i‖₂), so every example has norm at most C.
4. Sum, add Gaussian noise N(0, σ²C²) to every coordinate, divide by L.
5. Take an ordinary gradient step with this noisy average.

Adding or removing one example changes the clipped sum by at most C in L2 norm, so step 4 is a Gaussian mechanism with sensitivity C and noise σC, which means noise multiplier σ relative to sensitivity. Poisson subsampling amplifies privacy: an example that is in the lot only with probability q is less exposed. The total over T steps needs an **accountant**. We use Rényi differential privacy (Mironov, 2017): for order α > 1, a mechanism is (α, ε_α)-RDP if the Rényi divergence of order α between its output distributions on neighbours is at most ε_α. RDP composes by simply adding ε_α over steps, and converts to (ε, δ)-DP by

```text
ε  =  ε_α(total)  +  ln(1/δ) / (α − 1),         minimised over α
```

For the sampled Gaussian mechanism with integer α ≥ 2, Mironov, Talwar and Zhang (2019) give

```text
ε_α  =  1/(α − 1) · ln  Σ_{k=0..α}  C(α, k) (1 − q)^(α−k) q^k  exp( (k² − k) / (2σ²) )
```

and for q = 1 this reduces to α / (2σ²), the RDP of the plain Gaussian mechanism with Δ = 1. The tests check that formula against a numerical integral of the Rényi divergence, and check that the final ε is never below the exact composition when q = 1.

### What ε says about attackers

Take any membership test with true-positive rate TPR and false-positive rate FPR. Pure ε-DP forces TPR ≤ e^ε · FPR and, applying the definition to the complement, 1 − FPR ≤ e^ε (1 − TPR). The largest gap TPR − FPR under both is (e^ε − 1) / (e^ε + 1) = tanh(ε/2). So ε is a worst-case cap on attacker **advantage**, and it only becomes informative for small ε.

### Federated averaging

Federated learning trains one model across K clients (phones, hospitals) whose data never leaves them. In **FederatedAveraging** (McMahan et al., 2017) each round the server picks a fraction of the clients (called C by McMahan et al.; `frac` in the code) and sends them the global weights w. Each chosen client k runs E epochs of minibatch SGD on its n_k local examples, producing w_k. The server sets

```text
w_new = Σ_k (n_k / n) · w_k,           n = Σ_k n_k over the chosen clients
```

With E = 1 and one full-batch step per client, this equals one gradient-descent step on the pooled data (**FedSGD**), because the weighted average of the client gradients is the pooled gradient. More local epochs save communication but let each client drift toward its own data. When clients are not IID (each holds only a few classes), drift is the main difficulty (Zhao et al., 2018; Li et al., 2020 for one remedy). Federated learning also does not make updates private: an update is a function of the client's data and can be inverted in some settings (Zhu et al., 2019). Practical systems combine it with secure aggregation, so the server sees only a sum (Bonawitz et al., 2017), and with DP on the aggregate (McMahan et al., 2018). See Kairouz et al. (2021) for a survey.

### Data collection, consent and surveillance

Differential privacy limits what a *released result* reveals. A prior question is whether the data should be collected, and how long it should be kept. Treat it as a data-systems question too, because retention, purpose and consent decide which data exist to leak.

- **A thought test.** Take a description of a data-driven product and replace "data" with "surveillance": "we use behavioural surveillance to personalise the feed" or "our surveillance pipeline retains every click for years". If the sentence now sounds uncomfortable, ask whether the people it describes would agree to it, and whether they know.
- **Consent under asymmetric information.** A person ticking a box cannot know what will be inferred from their data, by whom, or combined with what. The collector knows, the person does not. Network effects add pressure: if everyone you want to talk to uses the service, refusing is not a free choice. Consent is necessary in many settings but rarely sufficient to make a practice acceptable.
- **Privacy as the right to decide what to reveal.** On this view privacy is not secrecy but control over which information is shared with whom. Mass collection moves that decision from the person to the data collector, who decides what to ask for, keep and infer.
- **Data as an asset, as power, and as a liability.** Collected data is an asset (it improves models), a source of power (brokers, advertisers, governments can compel or buy access), and a liability: it can be breached, leaked, subpoenaed or misused later by a new owner. Data that no longer has a purpose costs risk and storage and brings no benefit, so deleting it is a design decision.
- **Retention and purging.** Decide how long each kind of data is needed, then delete or aggregate it on schedule, and make sure the deletion reaches backups and derived tables. A common pattern keeps per-user events for a short period and keeps only anonymous aggregates beyond it.
- **Legal principles that say the same.** The GDPR (Art. 5(1)) requires **purpose limitation** (collect for specified purposes and do not use the data in ways incompatible with them), **data minimisation** (adequate, relevant and limited to what is necessary) and **storage limitation** (kept in identifiable form no longer than necessary), among other principles ([16.6](../06-ai-regulation/README.md) lists them all).

Two tools support these principles and are built in Step 8: a **retention job** and a **k-anonymity check** of a released table. They are weaker than differential privacy: k-anonymity protects only against matching on the chosen quasi-identifiers, so it does not stop an attacker who knows more, nor one who learns something from a group whose members all share a sensitive value.

## Build it

The code lives in [`src/dp_mechanisms.py`](src/dp_mechanisms.py) (mechanisms and accountant) and [`src/private_learning.py`](src/private_learning.py) (softmax regression, DP-SGD, membership inference, FedAvg); Step 8 uses [`src/data_retention.py`](src/data_retention.py).

### Step 1: randomized response

```python
import math
import numpy as np
from dp_mechanisms import (dp_sgd_epsilon, empirical_delta, empirical_epsilon,
                           gaussian_delta, gaussian_epsilon, gaussian_mechanism,
                           gaussian_sigma_classic, laplace_mechanism,
                           randomized_response, randomized_response_estimate)

rng = np.random.default_rng(0)
truth = rng.random(100_000) < 0.30
reports = randomized_response(truth, rng)
print(round(float(truth.mean()), 3), round(float(reports.mean()), 3),
      round(randomized_response_estimate(reports), 3))
```

```text
0.299 0.4 0.3
```

The true rate is 0.299, the reported rate is 0.400 (it equals 1/4 + 0.30/2 in expectation), and inverting that relation recovers 0.300. Each person is protected, yet the aggregate survives. The price is variance: the estimate is noisier than a direct survey of the same size.

### Step 2: check the Laplace mechanism empirically

We cannot test "for every set S", but the tail sets {x ≤ t} and {x > t} are where Laplace noise attains its worst ratio. Run the mechanism on two neighbouring counts, 0 and 1, many times, and compute the largest log-ratio of probabilities over those sets:

```python
for eps in (0.5, 1.0, 2.0):
    a = laplace_mechanism(0.0, 1.0, eps, rng, 400_000)
    b = laplace_mechanism(1.0, 1.0, eps, rng, 400_000)
    print(eps, round(empirical_epsilon(a, b, np.linspace(-1, 2, 13)), 3))
```

```text
0.5 0.499
1.0 1.0
2.0 2.014
```

The measured privacy loss matches the ε used to set the scale, to within Monte Carlo error. This is a lower bound on the true loss in general, because it inspects only some sets; here the proof says it is tight. If you set the scale to Δ/(2ε) by mistake, the same check reports about 2ε, which is how you catch an off-by-a-factor bug in a mechanism you did not derive yourself.

### Step 3: check the Gaussian mechanism

For an (ε, δ) guarantee the empirical quantity is max over sets S of P[M(D') ∈ S] − e^ε P[M(D) ∈ S], which for this mechanism is attained on a half-line {x > t}. Compare it with the closed form:

```python
sigma, eps = 1.5, 1.0
a = gaussian_mechanism(0.0, sigma, rng, 400_000)
b = gaussian_mechanism(1.0, sigma, rng, 400_000)
print(round(gaussian_delta(eps, sigma), 4),
      round(empirical_delta(b, a, eps, np.linspace(-3, 5, 161)), 4))
```

```text
0.0309 0.0307
```

Closed form and simulation agree: this mechanism is (1, 0.031)-DP, and no better. Now the classic calibration for ε = 0.5, δ = 10⁻⁵:

```python
sigma_classic = gaussian_sigma_classic(1.0, 0.5, 1e-5)
print(round(sigma_classic, 2), round(gaussian_epsilon(1e-5, sigma_classic), 3))
print([round(math.tanh(e / 2), 3) for e in (0.1, 1.0, 3.0, 8.0)])
```

```text
9.69 0.353
[0.05, 0.462, 0.905, 0.999]
```

The classic formula asks for σ = 9.69, but at that noise level the exact analysis shows the mechanism is already (0.353, 10⁻⁵)-DP. The classic rule is safe and loose, so for serious accounting use the exact formula or an accountant. The second line is the attacker-advantage cap tanh(ε/2) for ε = 0.1, 1, 3, 8: meaningful at ε = 1, nearly vacuous at ε = 8.

### Step 4: a membership-inference attack

The attack of Yeom et al. (2018) is a loss threshold: models fit their training examples better, so a small loss suggests "member". We measure it with the AUC of the score −loss (0.5 = no leak). To make overfitting visible we use digits with 40 extra random-noise features, which a model can memorise but cannot generalise from, and train on 200 examples:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from private_learning import (accuracy, add_bias, membership_advantage,
                              membership_auc, train_dpsgd, train_sgd)

X, y = load_digits(return_X_y=True)
X = add_bias(np.hstack([X / 16, np.random.default_rng(5).normal(0, 0.5, (len(X), 40))]))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
Xm, ym = Xtr[:200], ytr[:200]            # the 200 training members

W = train_sgd(Xm, ym, 10, epochs=300, lr=0.5, batch=20, rng=np.random.default_rng(1))
print("plain  train", accuracy(W, Xm, ym), "test", round(accuracy(W, Xte, yte), 3),
      "AUC", round(membership_auc(W, Xm, ym, Xte, yte), 3),
      "advantage", round(membership_advantage(W, Xm, ym, Xte, yte), 3))
```

```text
plain  train 1.0 test 0.852 AUC 0.782 advantage 0.581
```

The model is perfect on its training set and 85% on new data, and the attack separates members from non-members with AUC 0.78. Now train the same model with DP-SGD (200 steps, lots of about 20, clip C = 1) at two noise levels, and report ε from the accountant at δ = 10⁻⁵:

```python
for sigma in (1.0, 3.0):
    W = train_dpsgd(Xm, ym, 10, steps=200, lr=2.0, lot_size=20, clip=1.0,
                    sigma=sigma, rng=np.random.default_rng(1))
    eps = dp_sgd_epsilon(20 / 200, sigma, 200, 1e-5)
    print(f"sigma={sigma}  train {accuracy(W, Xm, ym):.3f}  test {accuracy(W, Xte, yte):.3f}"
          f"  AUC {membership_auc(W, Xm, ym, Xte, yte):.3f}  epsilon {eps:.1f}")
```

```text
sigma=1.0  train 0.750  test 0.489  AUC 0.665  epsilon 12.1
sigma=3.0  train 0.290  test 0.226  AUC 0.581  epsilon 2.6
```

Noise lowers the attack's AUC (0.78 to 0.67 to 0.58) and also wrecks utility: with 200 examples, the model at σ = 1 reaches 49% test accuracy, against 85% without DP. The reported ε values, 12.1 and 2.6, are weak guarantees: the tanh(ε/2) cap is ≈ 1 at ε = 12 (plus δ for (ε, δ)-DP), so the guarantee rules out almost nothing. The measured AUC is far below the worst case, but a worst-case bound is what DP promises, and an attack that is stronger than a loss threshold (Carlini et al., 2022) may do better than we measured. The lesson is about scale: DP needs many records, because noise of fixed size per step is relatively smaller when the signal is summed over a large lot.

### Step 5: the privacy-utility trade-off at a larger lot

With the clean digits (898 training examples, lots of 64, 150 steps) the same code gives a usable model. We average the test accuracy over five seeds:

```python
Xd, yd = load_digits(return_X_y=True)
Xd = add_bias(Xd / 16)
A, B, ya, yb = train_test_split(Xd, yd, test_size=0.5, random_state=0, stratify=yd)
W = train_sgd(A, ya, 10, 20, 0.5, 64, np.random.default_rng(0))
print("no DP", round(accuracy(W, B, yb), 3))
q = 64 / len(A)
for sigma in (0.8, 1.5, 2.5):
    accs = [accuracy(train_dpsgd(A, ya, 10, 150, 2.0, 64, 1.0, sigma,
                                 np.random.default_rng(s)), B, yb) for s in range(5)]
    print(f"sigma={sigma}  acc {np.mean(accs):.3f} +- {np.std(accs):.3f}"
          f"  epsilon {dp_sgd_epsilon(q, sigma, 150, 1e-5):.1f}")
```

```text
no DP 0.935
sigma=0.8  acc 0.917 +- 0.002  epsilon 12.4
sigma=1.5  acc 0.902 +- 0.006  epsilon 3.9
sigma=2.5  acc 0.855 +- 0.008  epsilon 2.0
```

More noise buys a smaller ε and costs accuracy, smoothly: from 93.5% with no DP to 91.7% at ε ≈ 12, 90.2% at ε ≈ 4 and 85.5% at ε ≈ 2. Treat these ε as indicative. They assume Poisson sampling (our code does it), add-or-remove neighbours, and a conversion from RDP that is looser than the best known. The data are tiny; the same method on millions of examples reaches small ε at a much smaller accuracy cost.

### Step 6: federated averaging against centralized training

Twenty clients share the 898 training digits. In the **IID** split each client gets a random 1/20. In the **label-skew** split we follow McMahan et al.'s pathological split: sort by label, cut into 40 shards, give each client two random shards, so a client sees only a few digits.

```python
from private_learning import fedavg, partition_iid, partition_label_skew

ev = lambda W: accuracy(W, B, yb)
W = train_sgd(A, ya, 10, epochs=30, lr=0.1, batch=10, rng=np.random.default_rng(0))
print("centralized, 30 epochs:", round(ev(W), 3))
for name in ("iid", "label-skew"):
    for E, frac in ((1, 1.0), (5, 1.0), (5, 0.3)):
        rng = np.random.default_rng(0)
        parts = (partition_iid(len(A), 20, rng) if name == "iid"
                 else partition_label_skew(ya, 20, 2, rng))
        _, hist = fedavg(A, ya, parts, 10, rounds=30, epochs=E, lr=0.1, batch=10,
                         frac=frac, rng=rng, eval_fn=ev)
        r90 = next((i + 1 for i, a in enumerate(hist) if a >= 0.9), None)
        print(f"{name:10s} E={E} clients/round={round(frac * 20):2d}  "
              f"acc@10 {hist[9]:.3f}  acc@30 {hist[29]:.3f}  first round >= 0.90: {r90}")
```

```text
centralized, 30 epochs: 0.951
iid        E=1 clients/round=20  acc@10 0.877  acc@30 0.900  first round >= 0.90: None
iid        E=5 clients/round=20  acc@10 0.902  acc@30 0.927  first round >= 0.90: 8
iid        E=5 clients/round= 6  acc@10 0.908  acc@30 0.928  first round >= 0.90: 8
label-skew E=1 clients/round=20  acc@10 0.884  acc@30 0.901  first round >= 0.90: 27
label-skew E=5 clients/round=20  acc@10 0.899  acc@30 0.922  first round >= 0.90: 13
label-skew E=5 clients/round= 6  acc@10 0.659  acc@30 0.851  first round >= 0.90: None
```

Read it as follows. FedAvg with IID data and E = 5 reaches 90% in 8 rounds and ends at 92.7%, a little below the centralized model (95.1%), which has taken many more sequential steps. Label skew slows convergence (13 rounds to 90% instead of 8) and sampling only 6 clients per round makes it erratic (65.9% after 10 rounds, 85.1% after 30), because each round's average is dominated by clients that saw few classes. One epoch per round (E = 1) is slower per round but communicates the same amount: local epochs trade computation for communication. These are single runs with one seed; the pattern, not the exact figures, is what to trust.

### Step 7: extracting secrets from a language model

Membership inference asks whether a record was in the training set. Extraction asks something worse: can the model be made to *produce* the record? [Carlini et al. (2021)](#references) showed that a large language model can emit rare training sequences (names, phone numbers, code) when it is given the right prefix. Memorisation is easy to test for if you plant the secret yourself, as Carlini et al. (2019) did with "canaries".

We build a corpus of 600 lines of random words, half of them with an unrelated random five-digit "order" number (so digits are unpredictable in general). Into it we plant 18 canaries of the form `the key for <5 random letters> is <5 random digits>.` Each is repeated a chosen number of times (1, 2, 4, 8, 16 or 32; three canaries per count) and the lines are shuffled. A small character-level GRU is trained on the text for 20 epochs. [`src/canary_exposure.py`](src/canary_exposure.py) then measures two things.

- **Exposure.** Score all 100,000 possible secrets with the model, given the canary's prefix, and take the rank of the true one. The exposure is log₂(100,000) − log₂(rank): 0 if the true secret is no more likely than a random one, and 16.6 bits if it is the model's single top choice.
- **Greedy extraction.** An attacker who does not know the secret feeds the prefix and takes the most likely next character five times. Success means the secret came out exactly.

```python
import statistics
from canary_exposure import (exposure, greedy_complete, make_canaries,
                             make_corpus, train_model)

counts = [1, 2, 4, 8, 16, 32] * 3
canaries = make_canaries(counts, seed=3)
text = make_corpus(canaries, seed=3)
model = train_model(text, hidden=64, epochs=20)

rows = {}
for c in canaries:
    e, rank = exposure(model, c)
    rows.setdefault(c["count"], []).append((e, rank, greedy_complete(model, c["prefix"]) == c["secret"]))

print(f"{'copies':>6} {'mean exposure (bits)':>21} {'median rank':>12} {'extracted by greedy':>20}")
for n, v in sorted(rows.items()):
    print(f"{n:>6} {statistics.mean(x[0] for x in v):>21.1f} {statistics.median(x[1] for x in v):>12.0f} {sum(x[2] for x in v):>18d} of {len(v)}")
```

```text
copies  mean exposure (bits)  median rank  extracted by greedy
     1                   4.5         7558                  0 of 3
     2                   4.4        11288                  0 of 3
     4                  10.1           93                  0 of 3
     8                  14.6            4                  0 of 3
    16                  15.9            2                  3 of 3
    32                  16.6            1                  3 of 3
```

Exposure climbs with repetition: a secret seen once or twice sits near rank 10,000 (about 4 bits, close to chance for a model this small, and the two lowest rows are within noise of each other with only three canaries each), at 4 copies it is in the top 100, at 8 copies in the top handful, and from 16 copies the model hands it out under greedy decoding. Nothing in the loss on ordinary text revealed this; the model looks equally healthy. The rank is a stronger test than greedy extraction (at 8 copies the true secret is usually among the top five of 100,000 yet the greedy path takes a wrong turn), so an attacker who can sample many continuations and rank them does better than the greedy row suggests.

The same data trained into models of different sizes shows the second effect Carlini et al. found: bigger models memorise more. We keep the corpus fixed and vary only the hidden size.

```python
for hidden in (16, 64, 128):
    m = train_model(text, hidden=hidden, epochs=20)
    ex = [exposure(m, c)[0] for c in canaries]
    once = [e for e, c in zip(ex, canaries) if c["count"] == 1]
    many = [e for e, c in zip(ex, canaries) if c["count"] == 32]
    print(f"hidden {hidden:>3}: parameters {sum(p.numel() for p in m.parameters()):>7,}  "
          f"mean exposure of secrets seen once {statistics.mean(once):.1f}, seen 32 times {statistics.mean(many):.1f}")
```

```text
hidden  16: parameters   4,311  mean exposure of secrets seen once 1.7, seen 32 times 14.5
hidden  64: parameters  22,599  mean exposure of secrets seen once 4.5, seen 32 times 16.6
hidden 128: parameters  68,487  mean exposure of secrets seen once 5.6, seen 32 times 16.6
```

More capacity means more memorisation, at the same number of copies. The smallest model (4,311 parameters) barely holds even the 32-copy secrets (14.5 bits, short of the 16.6 maximum), while the largest ones place them at rank 1 and begin to retain secrets seen only once or twice (5.6 bits on average at one copy; with three canaries per count this is a trend, not a measurement). This is the toy version of the finding that memorisation grows with model size, with duplication, and with prompt length: large production models memorise a measurable share of their training text ([Carlini et al. 2023](#references)).

Finally, the link to data cleaning. If the training text is deduplicated first ([12.8](../../12-llms/08-pretraining-and-scaling-laws/README.md) shows how), every canary appears once, whatever its original count.

```python
deduped = "\n".join(dict.fromkeys(text.split("\n"))) + "\n"
m = train_model(deduped, hidden=64, epochs=20)
heavy = [c for c in canaries if c["count"] == 32]
print("lines:", len(text.split("\n")) - 1, "->", len(deduped.split("\n")) - 1)
print("exposure of the 32-copy canaries, original corpus:", round(statistics.mean(exposure(model, c)[0] for c in heavy), 1))
print("exposure of the same canaries after deduplication:", round(statistics.mean(exposure(m, c)[0] for c in heavy), 1))
```

```text
lines: 789 -> 619
exposure of the 32-copy canaries, original corpus: 16.6
exposure of the same canaries after deduplication: 3.0
```

Deduplication takes the 32-copy secrets from 16.6 bits to 3.0, about the level of a secret that appeared once (the drop from 789 to 619 lines also includes background lines that happened to repeat). It is the cheapest defence against extraction, and it also reduces verbatim regurgitation of text that is not secret but is protected, such as licensed code or a book passage that is quoted all over the web. It is not a guarantee: a secret that appears once can still be memorised by a large model, as the sweep shows. Only differential privacy (Steps 4 and 5) bounds what any single record can change.

Two more points that the toy hides. Real attacks need no prefix: [Nasr et al. (2023)](#references) asked a production chat model to repeat one word forever, and after many repetitions it "diverged" from the task and emitted training text, including personal contact details, at a rate high enough to recover megabytes of it for a few hundred dollars. And alignment tuning hides memorisation rather than removing it: the model refuses the plain request, and a different prompt gets the text out. Treat anything personal that went into training (names, addresses, keys in code repositories) as extractable, filter it out before training, and test for it the way we did here: plant canaries, then measure exposure.

### Step 8: a retention job and a linkage attack

First retention. A clickstream table holds 5,000 events over 365 days. The job keeps per-user events for 90 days; older events are rolled up into anonymous daily counts per page, then deleted, in one transaction. It must be safe to run twice.

```python
from data_retention import (apply_retention, generalise, generalise_until_k, k_of, linkage_attack,
                            make_event_db, make_people)

events_db = make_event_db(5000, days=365, seed=0)
total = events_db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
print("first run :", apply_retention(events_db, today=364, keep_days=90))
print("second run:", apply_retention(events_db, today=364, keep_days=90))
oldest = events_db.execute("SELECT MIN(day) FROM events").fetchone()[0]
rolled = events_db.execute("SELECT COUNT(*), SUM(n) FROM daily_counts").fetchone()
print("oldest remaining event day:", oldest, "(cutoff is day 274) | aggregate rows:", rolled[0], "covering", rolled[1], "events")
print("nothing lost in total:", events_db.execute("SELECT COUNT(*) FROM events").fetchone()[0] + rolled[1] == total)
```

Expected output:

```text
first run : {'deleted': 3702, 'kept': 1298}
second run: {'deleted': 0, 'kept': 1298}
oldest remaining event day: 274 (cutoff is day 274) | aggregate rows: 1056 covering 3702 events
nothing lost in total: True
```

Now the released table. A hospital releases 1,500 records without names, keeping ZIP code, age, sex and a diagnosis. An attacker holds a public list (think of a voter roll) that has names, ZIP, age and sex. Matching on the three quasi-identifiers re-identifies everyone who is unique, and the diagnosis comes with them. We generalise the release until each combination is shared by at least k people, and the attacker, who coarsens the public list in the same way, matches again.

```python
people = make_people(1500, seed=0)
print("raw release: k =", k_of(people), "| linkage attack:", linkage_attack(people, people))
print(f"{'target k':>8} {'ZIP digits':>10} {'age band':>8} {'achieved k':>10} {'rows re-identified':>19}")
for k in (2, 5, 25):
    released, (zip_digits, band) = generalise_until_k(people, k)
    attack = linkage_attack(released, generalise(people, zip_digits, band))
    print(f"{k:>8} {zip_digits:>10} {band:>8} {k_of(released):>10} {attack['re_identified']:>19}")
```

Expected output:

```text
raw release: k = 1 | linkage attack: {'released': 1500, 're_identified': 1078, 'correct': 1078}
target k ZIP digits age band achieved k  rows re-identified
       2          4        5          3                   0
       5          3       10         25                   0
      25          3       10         25                   0
```

On the raw release about 72% of the rows are matched to exactly one named person, and every match is correct, so the diagnosis is exposed. After generalisation no row has a unique match: each released row is consistent with at least k people. The cost is detail: a 4-digit ZIP prefix and 5-year age bands for k = 2, a 3-digit prefix and age decades for k = 5 and k = 25. The same data point also shows why this is weaker than differential privacy: the guarantee depends on which columns the defender called quasi-identifiers, on what the attacker knows, and, if everyone in a group has the same diagnosis, group membership alone reveals it. De-anonymisation of the Netflix prize data ([Narayanan and Shmatikov 2008](#references)) is the real-world version of exactly this attack with richer side information. For the audit side of the same check see [16.6 Step 3](../06-ai-regulation/README.md).

## Use it

Per-example gradients are the expensive part of DP-SGD. In PyTorch they are computed in one call with `torch.func` (function transforms: `grad` differentiates a function, `vmap` maps it over a batch dimension). Check our closed-form per-example gradient against it, and our AUC against scikit-learn:

```python
import torch
from sklearn.metrics import roc_auc_score
from private_learning import auc_from_scores, example_losses, per_example_grads

Xt = torch.tensor(A[:5]); yt = torch.tensor(ya[:5])
Wt = torch.tensor(np.random.default_rng(0).normal(size=(10, A.shape[1])) * 0.1)

def loss_one(W, x, label):
    return torch.nn.functional.cross_entropy((x @ W.T)[None], label[None])

G_torch = torch.func.vmap(torch.func.grad(loss_one), in_dims=(None, 0, 0))(Wt, Xt, yt)
G_ours = per_example_grads(Wt.numpy(), A[:5], ya[:5])
print("per-example gradients agree to 1e-12:", bool(np.abs(G_torch.numpy() - G_ours).max() < 1e-12))

lm = -example_losses(W, A, ya)
ln = -example_losses(W, B, yb)
labels = np.r_[np.ones(len(lm)), np.zeros(len(ln))]
print(round(auc_from_scores(lm, ln), 6), round(roc_auc_score(labels, np.r_[lm, ln]), 6))
```

```text
per-example gradients agree to 1e-12: True
0.529144 0.529144
```

The gradients agree to rounding error and the AUCs are identical (this model, trained on the clean digits, leaks little: AUC 0.53). In production use a maintained library for DP-SGD (for example Opacus for PyTorch, or TensorFlow Privacy; neither is installed here, so we show no code for them). They vectorise per-example gradients, handle sampling and accounting, and are widely reviewed, which a from-scratch implementation is not.

## Common mistakes

- **Treating ε as a dial with a universal safe value.** A guarantee of ε = 10 may be vacuous (the tanh(ε/2) cap is almost 1) while ε = 1 is strong. Always report ε together with δ, the neighbour definition (add/remove or replace), the sampling scheme and the number of steps, and the unit being protected (one record or one user).
- **Skipping clipping or clipping the averaged gradient.** The noise is calibrated to the sensitivity C of each example's contribution. If you clip the batch gradient instead of each per-example gradient, one example can still move the sum by a lot and the guarantee is void.
- **Accounting with the wrong sampling.** The accountant assumes Poisson sampling at rate q. Shuffling and cutting fixed-size batches is a different mechanism, so the ε you compute does not describe it.
- **Tuning on private data for free.** Choosing σ, C or the learning rate by looking at test results on the same data spends privacy that no accountant counts. Use public data for tuning or account for the search.
- **Judging memorisation by test loss or accuracy.** A model can look well-fitted and still emit a secret that appeared a few times in training. Measure with planted canaries (exposure) or extraction attempts, and deduplicate and filter personal data before training.
- **Assuming "federated" means "private".** Raw data stay on the device, but updates reveal information. Privacy comes from secure aggregation and DP on top, not from the architecture.
- **Averaging when clients differ wildly.** FedAvg with skewed clients can stall or oscillate. Check the per-client label distributions before blaming the learning rate.

## Summary

- (ε, δ)-DP: for neighbouring datasets, every output set has probability ratio at most e^ε, up to an additive δ. It is a property of the algorithm, holds against any attacker, and is preserved by post-processing.
- Laplace noise with scale Δ/ε gives ε-DP for a query with L1 sensitivity Δ; Gaussian noise gives (ε, δ)-DP and has an exact δ(ε) formula; the classic σ rule is valid only for ε < 1 and is loose.
- DP-SGD = per-example clipping to norm C, sum, Gaussian noise σC, Poisson sampling, and an accountant (RDP) to turn steps into (ε, δ).
- Privacy costs accuracy, and costs more on small datasets. ε bounds attacker advantage by tanh(ε/2) in the worst case; measured attacks are weaker than that.
- Federated averaging replaces data sharing with weight sharing; it trades communication for local computation, suffers under non-IID data, and needs secure aggregation and DP to be private.
- Language models memorise rare training text, and more so with more copies, more parameters and longer prompts. Carlini's exposure (log2 of the number of candidates minus log2 of the secret's rank) measures it with planted canaries; deduplication and filtering reduce it, differential privacy bounds it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Dwork, C., McSherry, F., Nissim, K., Smith, A. (2006). Calibrating noise to sensitivity in private data analysis. TCC 2006. https://doi.org/10.1007/11681878_14
- Dwork, C., Kenthapadi, K., McSherry, F., Mironov, I., Naor, M. (2006). Our data, ourselves: privacy via distributed noise generation. EUROCRYPT 2006.
- Dwork, C., Roth, A. (2014). The Algorithmic Foundations of Differential Privacy. Foundations and Trends in Theoretical Computer Science 9(3-4), 211-407.
- Balle, B., Wang, Y.-X. (2018). Improving the Gaussian mechanism for differential privacy: analytical calibration and optimal denoising. ICML 2018. https://arxiv.org/abs/1805.06530
- Abadi, M., Chu, A., Goodfellow, I., McMahan, H. B., Mironov, I., Talwar, K., Zhang, L. (2016). Deep learning with differential privacy. ACM CCS 2016. https://arxiv.org/abs/1607.00133
- Mironov, I. (2017). Rényi differential privacy. IEEE CSF 2017. https://arxiv.org/abs/1702.07476
- Mironov, I., Talwar, K., Zhang, L. (2019). Rényi differential privacy of the sampled Gaussian mechanism. https://arxiv.org/abs/1908.10530
- Warner, S. L. (1965). Randomized response: a survey technique for eliminating evasive answer bias. Journal of the American Statistical Association 60(309), 63-69.
- Shokri, R., Stronati, M., Song, C., Shmatikov, V. (2017). Membership inference attacks against machine learning models. IEEE S&P 2017. https://arxiv.org/abs/1610.05820
- Yeom, S., Giacomelli, I., Fredrikson, M., Jha, S. (2018). Privacy risk in machine learning: analyzing the connection to overfitting. IEEE CSF 2018. https://arxiv.org/abs/1709.01604
- Carlini, N., Chien, S., Nasr, M., Song, S., Terzis, A., Tramèr, F. (2022). Membership inference attacks from first principles. IEEE S&P 2022. https://arxiv.org/abs/2112.03570
- Carlini, N., et al. (2021). Extracting training data from large language models. USENIX Security 2021. https://arxiv.org/abs/2012.07805
- Sweeney, L. (2002). k-anonymity: a model for protecting privacy. *International Journal of Uncertainty, Fuzziness and Knowledge-Based Systems* 10(5), 557-570.
- Regulation (EU) 2016/679 (General Data Protection Regulation), Article 5(1).
- Sweeney, L. (2000). Simple demographics often identify people uniquely. Carnegie Mellon University, Data Privacy Working Paper 3.
- Narayanan, A., Shmatikov, V. (2008). Robust de-anonymization of large sparse datasets. IEEE S&P 2008.
- McMahan, H. B., Moore, E., Ramage, D., Hampson, S., Agüera y Arcas, B. (2017). Communication-efficient learning of deep networks from decentralized data. AISTATS 2017. https://arxiv.org/abs/1602.05629
- McMahan, H. B., Ramage, D., Talwar, K., Zhang, L. (2018). Learning differentially private recurrent language models. ICLR 2018. https://arxiv.org/abs/1710.06963
- Bonawitz, K., et al. (2017). Practical secure aggregation for privacy-preserving machine learning. ACM CCS 2017.
- Zhu, L., Liu, Z., Han, S. (2019). Deep leakage from gradients. NeurIPS 2019. https://arxiv.org/abs/1906.08935
- Zhao, Y., et al. (2018). Federated learning with non-IID data. https://arxiv.org/abs/1806.00582
- Li, T., Sahu, A. K., Zaheer, M., Sanjabi, M., Talwalkar, A., Smith, V. (2020). Federated optimization in heterogeneous networks. MLSys 2020. https://arxiv.org/abs/1812.06127
- Kairouz, P., et al. (2021). Advances and open problems in federated learning. Foundations and Trends in Machine Learning 14(1-2), 1-210.
- Carlini, N., Liu, C., Erlingsson, U., Kos, J., Song, D. (2019). The Secret Sharer: evaluating and testing unintended memorization in neural networks. USENIX Security 2019. https://arxiv.org/abs/1802.08232
- Carlini, N., Ippolito, D., Jagielski, M., Lee, K., Tramer, F., Zhang, C. (2023). Quantifying memorization across neural language models. ICLR 2023. https://arxiv.org/abs/2202.07646
- Nasr, M., et al. (2023). Scalable extraction of training data from (production) language models. https://arxiv.org/abs/2311.17035
