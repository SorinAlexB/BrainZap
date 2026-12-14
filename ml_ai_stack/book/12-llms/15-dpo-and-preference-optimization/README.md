# 12.15 DPO and preference optimization

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.14 RLHF: reward models and PPO for LLMs](../14-rlhf/README.md), [12.12 Instruction tuning (SFT)](../12-instruction-tuning/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: derive the DPO loss from the KL-regularised RLHF objective, implement it and check its gradient, compare it with a reward model plus policy-gradient pipeline on a tiny policy whose optimum you can compute exactly, and explain how IPO, KTO, ORPO, SimPO and GRPO differ from it.

**Origin.** [Rafailov, Sharma, Mitchell, Ermon, Manning and Finn (2023)](#references) ("Direct Preference Optimization: Your Language Model is Secretly a Reward Model", NeurIPS 2023) observed that the RLHF objective of [12.14](../14-rlhf/README.md) has a closed-form optimal policy, so the reward can be written in terms of the policy and a classification loss on preference pairs trains the policy directly, with no reward model and no reinforcement learning loop. [Azar et al. (2023)](#references) analysed when this overfits and proposed IPO. [Ethayarajh et al. (2024)](#references) (KTO), [Hong, Lee and Thorne (2024)](#references) (ORPO) and [Meng, Xia and Chen (2024)](#references) (SimPO) changed what data or reference the loss needs. [Shao et al. (2024)](#references) introduced GRPO, an online RL method that drops the value network of PPO.

## Why this matters

The RLHF pipeline of [12.14](../14-rlhf/README.md) has three models in memory during PPO (policy, reference, reward) plus a value network, a sampling loop and many sensitive hyperparameters. Many open models are aligned with a single supervised-style loss on pairs of preferred and rejected answers instead. To use DPO well, and to know when not to, you need to see where the loss comes from: what it assumes (the Bradley-Terry preference model, offline pairs drawn from the reference), what it optimises (the same objective as RLHF), and where it behaves differently (finite data, deterministic labels). This chapter derives the loss, implements it on a policy small enough to enumerate, and puts it against the RLHF pipeline on identical data.

## Intuition

RLHF learns a reward from comparisons and then moves the policy toward high reward without drifting far from the reference model. DPO notices that the best policy for a given reward is known in closed form: take the reference probabilities and multiply each response by e^(reward/β). Turn that sentence around and the reward is the log-ratio of the policy to the reference (times β) plus a term that depends only on the prompt. The comparison model only uses differences of rewards of two answers to the same prompt, so the prompt-only term cancels. What is left is a loss that depends on the policy and the reference alone.

```mermaid
flowchart LR
    A["RLHF objective:<br/>max E[r] - beta KL(pi || ref)"] --> B["optimal policy<br/>pi* = ref * exp(r / beta) / Z(x)"]
    B --> C["invert:<br/>r = beta log(pi* / ref) + beta log Z(x)"]
    C --> D["plug into Bradley-Terry:<br/>Z(x) cancels"]
    D --> E["DPO loss on pairs:<br/>-log sigmoid(beta [log-ratio(chosen) - log-ratio(rejected)])"]
```

Read the loss as: raise the probability of the chosen answer *relative to the reference*, lower that of the rejected one, and stop caring once the margin is large. The gradient shows the weighting: pairs that the current policy ranks the wrong way get the most weight.

## The idea, precisely

**Setting.** A prompt x, a response y (a sequence of tokens), a reference policy π_ref (usually the SFT model), a reward r(x, y), and a strength β > 0. The RLHF objective, for each prompt, is

```text
max over π:   J(π) = E_{y ~ π(·|x)} [ r(x, y) ]  −  β · KL( π(·|x) ‖ π_ref(·|x) )
```

**Step 1: the optimum.** Write KL(π‖π_ref) = E_π[ log π/π_ref ]. Then

```text
J(π) = −β · E_π [ log π(y|x)/π_ref(y|x)  −  r(x,y)/β ]
     = −β · E_π [ log  π(y|x) / ( π_ref(y|x) · e^{r(x,y)/β} )  ]
     = −β · E_π [ log  π(y|x) / ( π*(y|x) · Z(x) ) ]                 where π*(y|x) = π_ref(y|x) · e^{r(x,y)/β} / Z(x),  Z(x) = Σ_y π_ref(y|x) e^{r(x,y)/β}
     = −β · KL( π ‖ π* )  +  β · log Z(x)
```

π* is a probability distribution (it sums to 1 by the choice of Z), so KL(π‖π*) ≥ 0, with equality only for π = π*. The second term does not depend on π. So **π\* is the unique maximiser**, and the maximum value is β log Z(x).

**Step 2: invert.** Take the logarithm of the definition of π* and solve for r:

```text
r(x, y) = β · log( π*(y|x) / π_ref(y|x) )  +  β · log Z(x)
```

Every reward function can be written this way for the policy π* that it induces. The unknown partition function Z(x) sums over all possible responses and cannot be computed for a language model, but it depends on x only.

**Step 3: plug into the preference model.** The Bradley-Terry model ([Bradley and Terry 1952](#references)) says that a labeler prefers y_w ("winner", chosen) to y_l ("loser", rejected) with probability σ(r(x, y_w) − r(x, y_l)), where σ is the logistic function. Substituting Step 2, the Z(x) terms cancel:

```text
P(y_w ≻ y_l | x) = σ( β log π*(y_w|x)/π_ref(y_w|x)  −  β log π*(y_l|x)/π_ref(y_l|x) )
```

**Step 4: fit a policy by maximum likelihood.** Replace the unknown π* by the policy π_θ we train and maximise the log-likelihood of the observed preferences. Writing the margin as m_θ = β[ log π_θ(y_w|x)/π_ref(y_w|x) − log π_θ(y_l|x)/π_ref(y_l|x) ]:

```text
L_DPO(θ) = − E_{(x, y_w, y_l)} [ log σ( m_θ ) ]
```

The quantity r̂_θ(x, y) = β log π_θ(y|x)/π_ref(y|x) is the **implicit reward** of the policy. Because every reward corresponds to some policy through Step 2 (up to the prompt-only term, which pairwise comparisons cannot see), maximising this likelihood over all policies is the same problem as fitting a Bradley-Terry reward model over all rewards, followed by the RLHF optimisation of Step 1. That is the sense in which "the language model is secretly a reward model".

**The gradient.** Since d/dm[−log σ(m)] = −σ(−m):

```text
∇_θ L_DPO = − β · E [ σ( r̂_θ(y_l) − r̂_θ(y_w) ) · ( ∇_θ log π_θ(y_w|x) − ∇_θ log π_θ(y_l|x) ) ]
```

It raises the log-probability of the chosen response and lowers that of the rejected one, each time weighted by σ(−m): near 1 when the implicit reward ranks the pair wrongly, near 0 once it ranks it correctly by a wide margin. The weight is why DPO is not plain "unlikelihood on the loser" and why it saturates.

**What the derivation assumes.**

- The labels follow the Bradley-Terry model with some reward. Real preferences can be intransitive or depend on annotator.
- The data are an adequate sample. With few pairs the maximum-likelihood fit overfits (below).
- The pairs come from, or near, π_ref. The loss never samples from the policy during training, so as the policy moves away from π_ref the data describe it less and less well ("offline" and "off-policy"). Iterating (sample, label, retrain) gives online variants.
- The sequence log-probability is the sum over tokens: log π(y|x) = Σ_t log π(y_t | x, y_{<t}).

**Variants (as of the papers cited).**

- **IPO** ([Azar et al. 2023](#references)): regress the log-ratio margin h = log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l) onto the fixed target 1/(2β) with a squared loss, `(h − 1/(2β))²`. The target stays finite even if the labels are deterministic, where the DPO loss keeps pushing the margin up.
- **KTO** ([Ethayarajh et al. 2024](#references)): works with single responses labelled "good" or "bad" instead of pairs, using a utility function shaped after prospect theory.
- **ORPO** ([Hong et al. 2024](#references)): adds an odds-ratio penalty to the SFT loss and needs no reference model.
- **SimPO** ([Meng et al. 2024](#references)): uses the length-normalised average log-probability of a response as the reward, with a target margin and no reference model.
- **GRPO** ([Shao et al. 2024](#references)): an online policy-gradient method. For each prompt it samples a group of responses, scores them, and uses each reward standardised within its group as the advantage, so it needs no value network; a KL penalty to the reference is added. It uses a reward (or a verifier), not preference pairs, and is the subject of [12.16](../16-reasoning-models/README.md).

## Build it

The code is in [`src/dpo_toy.py`](src/dpo_toy.py). The policy writes a response of 3 tokens from a vocabulary of 4, one token at a time, for one of 2 prompts. Its logits are a free table indexed by (prompt, prefix), so every distribution over the 4³ = 64 responses of a prompt is representable and everything below is computed *exactly* by enumerating the responses.

### Step 1: the reference, the true reward and the exact optimum

```python
import copy
import torch
from dpo_toy import (TabularSeqPolicy, bradley_terry_loss, dpo_loss, evaluate, fit_reward_table, implicit_margin,
                     ipo_loss, make_reward_table, optimal_policy_logprobs, random_reference, response_index,
                     sample_preferences, train_dpo, train_reinforce_kl)

P, V, L, beta = 2, 4, 3, 0.5
ref = random_reference(P, V, L, seed=0)                  # stands in for the SFT model
R = make_reward_table(P, V, L, seed=0)                   # the true reward r*(x, y), shape (prompts, 64)
ref_logp = ref.log_probs_all().detach()
opt_logp = optimal_policy_logprobs(ref_logp, R, beta)    # pi* = ref * exp(r / beta) / Z, per prompt

def objective(logp):
    """J(pi) = E[r] - beta KL(pi || ref), averaged over the two prompts."""
    p = logp.exp()
    return ((p * R).sum(1) - beta * (p * (logp - ref_logp)).sum(1)).mean().item()

print("responses per prompt:", V ** L, "  prompts:", P)
print(f"reference: E[r] {(ref_logp.exp() * R).sum(1).mean():.3f}   J {objective(ref_logp):.3f}")
print(f"optimum  : E[r] {(opt_logp.exp() * R).sum(1).mean():.3f}   J {objective(opt_logp):.3f}"
      f"   KL to ref {(opt_logp.exp() * (opt_logp - ref_logp)).sum(1).mean():.3f}")
g = torch.Generator().manual_seed(1)
best_random = max(objective(torch.log_softmax(opt_logp + 0.3 * torch.randn(opt_logp.shape, generator=g), 1)) for _ in range(2000))
print(f"best J over 2000 random perturbations of the optimum: {best_random:.3f}")
logZ = torch.logsumexp(ref_logp + R / beta, dim=1)
print("beta log Z per prompt:", [round(v, 3) for v in (beta * logZ).tolist()],
      "  |mean J(pi*) - mean beta log Z|:", f"{abs(objective(opt_logp) - (beta * logZ).mean().item()):.1e}")
implied = beta * (opt_logp - ref_logp) + beta * logZ[:, None]
print("r = beta log(pi*/ref) + beta log Z holds:", torch.allclose(implied, R, atol=1e-5))
```

Expected output:

```text
responses per prompt: 64   prompts: 2
reference: E[r] 0.410   J 0.410
optimum  : E[r] 2.495   J 1.713   KL to ref 1.565
best J over 2000 random perturbations of the optimum: 1.708
beta log Z per prompt: [1.441, 1.984]   |mean J(pi*) - mean beta log Z|: 1.2e-07
r = beta log(pi*/ref) + beta log Z holds: True
```

The objective at the closed-form optimum is higher than at the reference and higher than at every random perturbation, and it equals β log Z(x), as in Step 1 of the derivation. The last line is Step 2: the reward is recovered exactly from the optimal policy, the reference and Z.

### Step 2: preference data from the Bradley-Terry model

Draw two responses from the reference for a random prompt and let the higher-reward one win with probability σ(r_a − r_b).

```python
data = sample_preferences(ref, R, n_pairs=3000, seed=0)
prompts, chosen, rejected = data
delta = R[prompts, response_index(chosen, V)] - R[prompts, response_index(rejected, V)]
print("pairs:", len(prompts), "  chosen has the higher true reward in", f"{(delta > 0).float().mean():.3f}",
      "  tied (same response twice):", f"{(delta == 0).float().mean():.3f}", "  lower:", f"{(delta < 0).float().mean():.3f}")
nt = delta != 0
print("pairs without a tie: observed", f"{(delta[nt] > 0).float().mean():.3f}", "  Bradley-Terry predicts",
      f"{torch.sigmoid(delta[nt].abs()).mean():.3f}")
print("distinct (prompt, response) cells seen:", len({(int(p), int(response_index(c[None], V))) for p, c in zip(prompts, chosen)}), "of", P * V ** L)
```

Expected output:

```text
pairs: 3000   chosen has the higher true reward in 0.740   tied (same response twice): 0.038   lower: 0.222
pairs without a tie: observed 0.769   Bradley-Terry predicts 0.781
distinct (prompt, response) cells seen: 124 of 128
```

The labels are noisy: in 22% of the pairs the winner has the lower true reward (4% are ties, because the same response was drawn twice). On the pairs without a tie the chosen response has the higher reward 76.9% of the time, and the Bradley-Terry model predicts 78.1%. Any method has to find the reward through this noise.

### Step 3: the loss and its gradient

```python
torch.manual_seed(0)
pc, pr, rc, rr = (torch.randn(5) for _ in range(4))                 # four log-probabilities for five pairs
ours = dpo_loss(pc, pr, rc, rr, beta=0.1)
textbook = torch.nn.functional.softplus(-0.1 * ((pc - rc) - (pr - rr))).mean()
print("our DPO loss equals softplus(-margin):", torch.allclose(ours, textbook))
print("loss when policy = reference (ln 2 = 0.6931):", round(dpo_loss(rc, rr, rc, rr, 0.1).item(), 4))

pc, pr = pc.clone().requires_grad_(True), pr.clone().requires_grad_(True)
dpo_loss(pc, pr, rc, rr, beta=0.1).backward()
margin = implicit_margin(pc, pr, rc, rr, 0.1).detach()
formula = -0.1 * torch.sigmoid(-margin) / 5                         # d loss / d log pi(chosen); rejected has the opposite sign
print("autograd matches -beta * sigmoid(-margin) / N:", torch.allclose(pc.grad, formula), torch.allclose(pr.grad, -formula))
print("weight sigmoid(-margin) when the pair is ranked wrongly (margin -2): ", round(torch.sigmoid(torch.tensor(2.0)).item(), 3))
print("weight sigmoid(-margin) when it is ranked correctly   (margin +2): ", round(torch.sigmoid(torch.tensor(-2.0)).item(), 3))
```

Expected output:

```text
our DPO loss equals softplus(-margin): True
loss when policy = reference (ln 2 = 0.6931): 0.6931
autograd matches -beta * sigmoid(-margin) / N: True True
weight sigmoid(-margin) when the pair is ranked wrongly (margin -2):  0.881
weight sigmoid(-margin) when it is ranked correctly   (margin +2):  0.119
```

### Step 4: train with DPO and compare with the exact optimum

Start from the reference and minimise the DPO loss on the 3,000 pairs for 600 steps. Then check, exactly, how close the policy is to π* and whether the implicit reward recovers the true reward.

```python
dpo_policy = copy.deepcopy(ref)
hist = train_dpo(dpo_policy, ref, data, beta, steps=600, seed=0)
print(f"DPO loss: first step {hist[0]:.3f}, last 50 steps {sum(hist[-50:]) / 50:.3f}")
m = evaluate(dpo_policy, ref_logp, R, opt_logp)
print(f"DPO policy: E[r] {m['reward']:.3f}  KL to ref {m['kl_ref']:.3f}  KL(pi* || policy) {m['kl_to_optimum']:.3f}")

with torch.no_grad():
    implicit = beta * (dpo_policy.log_probs_all() - ref_logp)
    implicit = implicit - implicit.mean(1, keepdim=True)
    truth = R - R.mean(1, keepdim=True)
corr = torch.corrcoef(torch.stack([implicit.flatten(), truth.flatten()]))[0, 1].item()
print(f"implicit reward vs true reward (centred per prompt): correlation {corr:.3f}")
with torch.no_grad():
    dc = dpo_policy.log_prob(prompts, chosen) - ref.log_prob(prompts, chosen)
    dr = dpo_policy.log_prob(prompts, rejected) - ref.log_prob(prompts, rejected)
print(f"training pairs where log pi(chosen) went DOWN relative to the reference: {(dc < 0).float().mean():.2f};"
      f" rejected went down: {(dr < 0).float().mean():.2f}")
```

Expected output:

```text
DPO loss: first step 0.693, last 50 steps 0.451
DPO policy: E[r] 2.465  KL to ref 1.614  KL(pi* || policy) 0.117
implicit reward vs true reward (centred per prompt): correlation 0.920
training pairs where log pi(chosen) went DOWN relative to the reference: 0.68; rejected went down: 0.92
```

The policy has moved most of the way to the exact optimum: its expected true reward is near the optimum's and its KL to the reference is close to the optimum's, even though it never saw the reward, only 3,000 noisy comparisons. The implicit reward β log π/π_ref is strongly correlated with the true reward, as the derivation says it must be. The last line shows something the loss does not forbid: it only constrains the *difference* of the two log-ratios, so for 68% of the pairs the probability of the chosen response itself has decreased, as long as the rejected one decreased more. This has been called likelihood displacement ([Razin et al. 2024](#references)); here it is simply measured.

### Step 5: against reward model plus policy gradient

The baseline gets exactly the same pairs and the same β. Stage 1 fits a Bradley-Terry reward model (a free table with one number per prompt and response, the same expressiveness as the implicit reward, with a small L2 penalty). Stage 2 runs REINFORCE with a mean baseline on the shaped reward r̂ − β log π/π_ref, sampling 256 responses per step from the current policy. A third row gives the policy-gradient stage the *true* reward instead, to separate the noise of the reward model from the noise of the optimiser. Three data seeds:

```python
import numpy as np

rows = {"DPO": [], "reward model + REINFORCE": [], "REINFORCE on the true reward": []}
for seed in range(3):
    d = sample_preferences(ref, R, n_pairs=3000, seed=seed)
    a = copy.deepcopy(ref); train_dpo(a, ref, d, beta, steps=600, seed=seed)
    rm = fit_reward_table(ref, d)
    b = copy.deepcopy(ref); train_reinforce_kl(b, ref, rm, beta, steps=600, seed=seed)
    c = copy.deepcopy(ref); train_reinforce_kl(c, ref, R - R.mean(1, keepdim=True), beta, steps=600, seed=seed)
    for name, pol in zip(rows, (a, b, c)):
        e = evaluate(pol, ref_logp, R, opt_logp)
        rows[name].append([e["reward"], e["kl_ref"], e["kl_to_optimum"]])
print(f"{'method':<30}{'E[true r]':>10}{'KL to ref':>11}{'KL(pi*||pi)':>13}")
print(f"{'exact optimum':<30}{(opt_logp.exp() * R).sum(1).mean():>10.3f}{(opt_logp.exp() * (opt_logp - ref_logp)).sum(1).mean():>11.3f}{0.0:>13.3f}")
for name, vals in rows.items():
    mean = np.mean(vals, axis=0)
    print(f"{name:<30}{mean[0]:>10.3f}{mean[1]:>11.3f}{mean[2]:>13.3f}")
```

Expected output:

```text
method                         E[true r]  KL to ref  KL(pi*||pi)
exact optimum                      2.495      1.565        0.000
DPO                                2.472      1.681        0.172
reward model + REINFORCE           2.685      2.754        0.886
REINFORCE on the true reward       2.494      1.565        0.002
```

Read the last column, the distance to the exact optimum of the *regularised* objective, which is the thing both pipelines are trying to reach. In this toy, DPO ends closest and does so with one supervised loop, no sampling and no reward model. The reward-model pipeline ends with a higher expected reward but at a much larger KL to the reference: the learned reward table is noisy, and the policy-gradient stage exploits that noise, moving further than the true optimum would. Giving the same REINFORCE stage the true reward lands on the optimum (KL 0.002), so in this toy the optimiser is not the problem: the gap comes from the learned reward table, which is fitted to noisy comparisons. Do not read the table as "DPO beats RLHF": the policy here is a table, the reward model is a table, there are only three seeds and we did not tune either pipeline. What it shows is that on identical data both aim at the same optimum, and what each loses on the way.

### Step 6: the role of β

Train DPO with five values of β and compare each with the exact optimum for that β.

```python
print(f"{'beta':>5}  {'optimum: E[r]':>14} {'KL':>6}   {'DPO: E[r]':>10} {'KL':>6}")
big = sample_preferences(ref, R, n_pairs=5000, seed=0)
for b in [0.1, 0.25, 0.5, 1.0, 2.0]:
    o = optimal_policy_logprobs(ref_logp, R, b)
    pol = copy.deepcopy(ref)
    train_dpo(pol, ref, big, b, steps=800, seed=0)
    e = evaluate(pol, ref_logp, R, o)
    print(f"{b:>5}  {(o.exp() * R).sum(1).mean():>14.3f} {(o.exp() * (o - ref_logp)).sum(1).mean():>6.3f}   {e['reward']:>10.3f} {e['kl_ref']:>6.3f}")
```

Expected output:

```text
 beta   optimum: E[r]     KL    DPO: E[r]     KL
  0.1           2.968  3.201        2.666  2.695
 0.25           2.854  2.542        2.676  2.338
  0.5           2.495  1.565        2.483  1.714
  1.0           1.853  0.653        1.928  0.803
  2.0           1.237  0.200        1.288  0.253
```

A small β allows a large move (KL grows, reward grows), a large β ties the policy to the reference. DPO moves along the same trade-off as the exact optimum: reward and KL both fall as β grows, and from β = 0.5 up the values are close (slightly above the optimum's KL, as in Step 4). At the smallest β the optimum is far from the reference, 5,000 noisy pairs do not pin it down, and DPO stops short of it: the more you want to move, the more data you need.

### Step 7: deterministic labels, DPO against IPO

If the preferred response always wins (no label noise), the Bradley-Terry likelihood has no finite maximum: it keeps improving as the implicit-reward margin goes to infinity. IPO's target keeps the margin finite. Train both on 1,000 pairs whose winner is always the higher-reward response:

```python
det = sample_preferences(ref, R, n_pairs=1000, seed=0, noisy=False)
dp, dcho, drej = det
ref_c, ref_r = ref.log_prob(dp, dcho), ref.log_prob(dp, drej)
print(f"IPO target for beta {beta}: log-ratio margin h = 1/(2 beta) = {1 / (2 * beta)}, i.e. beta * h = {beta / (2 * beta)}")
print(f"{'loss':<5}{'steps':>6}{'mean margin':>13}{'min margin':>12}{'KL to ref':>11}{'E[r]':>8}")
for name, fn in [("DPO", dpo_loss), ("IPO", ipo_loss)]:
    pol, done = copy.deepcopy(ref), 0
    for total in [50, 200, 800]:
        train_dpo(pol, ref, det, beta, steps=total - done, loss_fn=fn, seed=total)
        done = total
        with torch.no_grad():
            mg = implicit_margin(pol.log_prob(dp, dcho), pol.log_prob(dp, drej), ref_c, ref_r, beta)
        e = evaluate(pol, ref_logp, R, opt_logp)
        print(f"{name:<5}{total:>6}{mg.mean():>13.2f}{mg.min():>12.2f}{e['kl_ref']:>11.3f}{e['reward']:>8.3f}")
```

Expected output:

```text
IPO target for beta 0.5: log-ratio margin h = 1/(2 beta) = 1.0, i.e. beta * h = 0.5
loss  steps  mean margin  min margin  KL to ref    E[r]
DPO      50         1.27       -1.78      0.967   1.955
DPO     200         3.10       -1.27      1.979   2.513
DPO     800         6.53       -0.74      2.690   2.703
IPO      50         0.36       -0.32      0.172   1.120
IPO     200         0.36       -0.31      0.170   1.115
IPO     800         0.36       -0.29      0.167   1.116
```

The DPO margin keeps growing with training, and so does the KL to the reference, which ends up above the KL of the regularised optimum for this β (1.56, Step 1): with deterministic labels the training signal never says "enough", and the early stopping of a practical run, not β, decides how far the policy moves. IPO's margin stops growing, at 0.36 (the table shows β times the log-ratio margin, so the target is 0.5): it stays below the target because pairs that share responses cannot all reach it at once (if a beats b and b beats c by the target, a beats c by twice it), and least squares settles in between. Its KL stays small. The price is that IPO is more conservative here: its expected reward is lower. Which one you want depends on whether your labels are really that clean; in practice labels are noisy, and DPO's behaviour in Step 4 is the more typical one.

## Use it

The Hugging Face TRL library implements DPO (and several of the variants above as options of the same trainer). The names and arguments change between releases, so this is a sketch as of 2026, and it does not run here (it downloads a model):

```python
# no-run
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

name = "Qwen/Qwen2.5-0.5B-Instruct"                     # any small chat model; downloads weights
model = AutoModelForCausalLM.from_pretrained(name)
tokenizer = AutoTokenizer.from_pretrained(name)
pairs = load_dataset("trl-lib/ultrafeedback_binarized", split="train[:1%]")   # columns: prompt, chosen, rejected

config = DPOConfig(output_dir="dpo-out", beta=0.1, learning_rate=5e-7, per_device_train_batch_size=2, max_steps=100)
trainer = DPOTrainer(model=model, args=config, train_dataset=pairs, processing_class=tokenizer)
trainer.train()      # with no ref_model given, the trainer keeps a frozen copy of the starting model as the reference
```

Two practical points the toy already shows. The reference log-probabilities of the chosen and rejected answers can be computed once, before training, and cached, so only the policy needs gradients. And the learning rate is tiny (of order 10⁻⁷ to 10⁻⁶ for full fine-tuning of a pretrained model), because the loss is steep: a pair with a wrong margin has gradient weight near 1, and the model should move little from the reference.

## Common mistakes

- **Using a reference different from the model that produced the pairs.** The derivation puts the data distribution near π_ref. If the pairs came from another model, the loss is trained off-distribution and the implicit reward can be misleading; run SFT on the chosen answers first ([12.12](../12-instruction-tuning/README.md)), or generate the pairs from the SFT model.
- **Changing the reference during training without meaning to.** The reference must stay fixed (or be an explicit, labelled schedule). If the reference gradually follows the policy, the KL term no longer anchors anything.
- **Summing log-probabilities over padding or the prompt.** The log-probability is over response tokens only, with a mask. Including the prompt adds a constant that cancels in the margin only if it is identical for chosen and rejected.
- **Reading training accuracy or loss as quality.** A low DPO loss can come with a rise in the margin that comes from pushing both responses down (Step 4) or from overfitting deterministic labels (Step 7). Evaluate generated answers.
- **Ignoring length.** Longer responses have more tokens in the sum, so the log-ratio margin can reflect length differences, and a model trained on pairs in which the chosen answer is usually longer can learn to prefer length. This is one motivation for length-normalised methods such as SimPO; check response lengths when you evaluate.
- **Treating β as a free quality knob.** β sets how far the optimum lies from the reference (Step 6); the practical effect also depends on how long you train and how clean the labels are.
- **Calling DPO "RL-free" and expecting RL behaviour.** DPO is supervised on fixed pairs. It does not explore: it cannot discover a response that no pair contained. Online methods (sampling from the current policy, as in GRPO or iterated DPO) differ in exactly this.

## Summary

- The KL-regularised objective E[r] − β KL(π‖π_ref) has the unique maximiser π* = π_ref · e^(r/β) / Z(x); equivalently r = β log(π*/π_ref) + β log Z(x).
- Inserting this into the Bradley-Terry model cancels Z(x) and gives the DPO loss −log σ(β[log π(y_w)/π_ref(y_w) − log π(y_l)/π_ref(y_l)]); its gradient weights each pair by σ(−margin).
- On a tiny policy where π* can be computed exactly, DPO gets close to it from preference pairs alone, and its implicit reward correlates strongly with the true reward. A reward model plus REINFORCE on the same data aims at the same optimum, with two stages and more noise.
- DPO only constrains the difference of log-ratios: the chosen response's own probability can fall. With deterministic labels the margin grows without bound; IPO uses a finite target.
- KTO, ORPO and SimPO change the data format or remove the reference; GRPO is an online RL method with group-standardised rewards, not a pairwise loss.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., Finn, C. (2023). Direct preference optimization: your language model is secretly a reward model. *NeurIPS 2023*. https://arxiv.org/abs/2305.18290
- Bradley, R. A., Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika*, 39(3/4), 324-345. https://doi.org/10.2307/2334029
- Azar, M. G., et al. (2023). A general theoretical paradigm to understand learning from human preferences (IPO). https://arxiv.org/abs/2310.12036
- Ethayarajh, K., Xu, W., Muennighoff, N., Jurafsky, D., Kiela, D. (2024). KTO: model alignment as prospect theoretic optimization. https://arxiv.org/abs/2402.01306
- Hong, J., Lee, N., Thorne, J. (2024). ORPO: monolithic preference optimization without reference model. https://arxiv.org/abs/2403.07691
- Meng, Y., Xia, M., Chen, D. (2024). SimPO: simple preference optimization with a reference-free reward. https://arxiv.org/abs/2405.14734
- Shao, Z., et al. (2024). DeepSeekMath: pushing the limits of mathematical reasoning in open language models (introduces GRPO). https://arxiv.org/abs/2402.03300
- Razin, N., et al. (2024). Unintentional unalignment: likelihood displacement in direct preference optimization. https://arxiv.org/abs/2410.08847
- Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. https://arxiv.org/abs/2203.02155
- Huyen, C. (2025). *AI Engineering*. O'Reilly.
