# 12.14 RLHF: reward models and PPO for LLMs

> Track: **Core** · Time: ~75 min · Prerequisites: [12.12 Instruction tuning (SFT)](../12-instruction-tuning/README.md), [11.6 Policy gradients and REINFORCE](../../11-reinforcement-learning/06-policy-gradients/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md)
>
> You will be able to: train a Bradley-Terry reward model from pairwise preferences, derive the optimal policy of the KL-regularised RLHF objective, and run PPO with a KL penalty that moves a small GPT toward what the "labelers" prefer.

**Origin.** Christiano et al. (2017) learned a reward model from human comparisons of agent behaviour and optimised it with RL. Ziegler et al. (2019) and Stiennon et al. (2020) applied the recipe to language models with PPO and a KL penalty, and Ouyang et al. (2022, InstructGPT) used it, after supervised fine-tuning; ChatGPT was trained with the same recipe. The comparison model goes back to Bradley and Terry (1952) ([references](#references)).

## Why this matters

SFT ([12.12](../12-instruction-tuning/README.md)) imitates demonstrations, so it can be no better than the people who wrote them, and good demonstrations are expensive. Judging is cheaper than writing: a labeler can say which of two answers is more helpful far faster than they can write a perfect answer. RLHF (reinforcement learning from human feedback) turns those judgements into a reward model and then optimises the language model against it. In InstructGPT, labelers preferred outputs of the 1.3B-parameter RLHF model over those of the 175B GPT-3. The same machinery, with the reward model replaced by a program that checks answers, is how reasoning models are trained ([12.16](../16-reasoning-models/README.md)).

## Intuition

RLHF has three stages, and the last two are new in this chapter:

```mermaid
flowchart LR
    A["SFT model<br/>(also the frozen reference)"] --> B["sample pairs of answers"] --> C["labelers pick the better one"] --> D["reward model r(x, y)<br/>Bradley-Terry"]
    A --> E["policy, initialised from SFT"]
    D --> F["PPO: maximise r - beta * KL(policy || reference)"]
    E --> F
```

1. **Reward model.** Show the model pairs (chosen, rejected). Train a network that outputs a score, such that chosen answers score higher. It only needs to rank, so its scores are defined up to an additive constant.
2. **RL with a leash.** Make the policy generate, score its answers with the reward model, and push up the probability of high-scoring answers. The reward model is only trustworthy near the kind of text it was trained on, so we also charge the policy for drifting away from the SFT model: a KL penalty. Without the leash, the policy finds strings the reward model over-scores (reward hacking); with too tight a leash it learns nothing.

Our toy version keeps every piece but shrinks the world: answers are 8-letter strings over a to f, a tiny GPT that writes random strings plays the SFT model, and the hidden "human taste" is "more letter a is better". Because we know the true taste, we can measure whether RLHF actually serves it.

## The idea, precisely

**Bradley-Terry model.** Each answer y has a latent score r(y). The probability that a labeler prefers y_w over y_l is

```text
P(y_w ≻ y_l) = σ(r(y_w) − r(y_l)),   σ(u) = 1 / (1 + e^(−u))
```

Maximum likelihood on a dataset of (chosen, rejected) pairs gives the reward-model loss

```text
L_RM(φ) = − E_(y_w, y_l) [ log σ(r_φ(y_w) − r_φ(y_l)) ]
```

which is logistic regression on score differences. Adding a constant to r_φ changes nothing. In practice r_φ is the SFT model with its vocabulary head replaced by a single output read at the last token; InstructGPT used a 6B reward model and, for each prompt, labelers ranked K = 4 to 9 answers, giving K(K−1)/2 pairs.

**Label noise caps accuracy.** If labelers themselves follow Bradley-Terry, a pair with true score gap Δ is labelled "correctly" only with probability σ(|Δ|). No reward model can beat that ceiling on held-out labels. InstructGPT reported that its training labelers agreed with each other about 73% of the time, which is the kind of ceiling real reward models face.

**The RLHF objective.** With prompt x drawn from a dataset, policy π_θ and frozen reference π_ref (the SFT model):

```text
J(θ) = E_x E_{y ~ π_θ(·|x)} [ r_φ(x, y) ] − β · KL( π_θ(·|x) ‖ π_ref(·|x) )
```

β > 0 sets the length of the leash. (InstructGPT also mixed in a pretraining loss term, "PPO-ptx", to limit regressions on public NLP benchmarks.)

**The optimal policy has a closed form.** Drop x for brevity and let Z = Σ_y π_ref(y) e^{r(y)/β}. Then

```text
E_π[r] − β KL(π ‖ π_ref) = Σ_y π(y) [ r(y) − β log(π(y)/π_ref(y)) ]
                         = −β Σ_y π(y) log( π(y) / (π_ref(y) e^{r(y)/β} / Z) ) + β log Z
                         = −β KL(π ‖ π*) + β log Z,     π*(y) = π_ref(y) e^{r(y)/β} / Z
```

KL is ≥ 0 and zero only when π = π*, so π* is the unique maximiser. Small β lets the reward dominate; large β keeps π near π_ref. This formula is the starting point of DPO ([12.15](../15-dpo-and-preference-optimization/README.md)). We cannot use it directly for a real LLM because Z sums over every possible answer, so we optimise J with RL instead.

**PPO in one page** (11.7, a Deep chapter, derives it; this page is all you need here: [11.7](../../11-reinforcement-learning/07-actor-critic-and-ppo/README.md)). Generating y = (y₁…y_T) is an episode: the state is the text so far, the action is the next token. RLHF implementations put the KL into the reward token by token,

```text
r_t = −β (log π_θ(y_t | y_<t) − log π_ref(y_t | y_<t)),   plus r_φ(y) added at the last token t = T,
```

because the sum over t of these log-ratios is an unbiased sample estimate of the sequence KL. Then:

- A **value model** V(s_t) predicts the remaining reward from each state. The **advantage** A_t says how much better the actual outcome was than predicted. Generalised advantage estimation (GAE, Schulman et al. 2016) computes it from TD errors δ_t = r_t + γ V(s_{t+1}) − V(s_t) as A_t = Σ_k (γλ)^k δ_{t+k}; λ = 1 gives the Monte Carlo return minus the baseline, λ = 0 the one-step TD error.
- The **clipped surrogate** (Schulman et al. 2017) updates the policy several times on the same batch without moving too far from the policy that generated it. With ratio ρ_t = π_θ(y_t|s_t) / π_old(y_t|s_t):

  ```text
  L_clip = − E_t [ min( ρ_t A_t,  clip(ρ_t, 1 − ε, 1 + ε) A_t ) ]
  ```

  When an action was good (A > 0) its probability may rise only until ρ = 1 + ε; when it was bad, fall only until 1 − ε. Beyond that the gradient is zero.

**Goodhart's law.** The reward model is a proxy. Gao et al. (2023) showed that as the policy optimises a learned reward model harder (larger KL from the reference), the true reward first rises and then falls. The KL penalty and early stopping are the defences.

**Two reward models.** One scalar rarely captures everything people want, and the aims can conflict: the most engaging answer is not always the safest. Llama 2 ([Touvron et al. 2023](#references)) trained two reward models from separate preference data, one for helpfulness and one for safety, and combined them at the point where the reward is needed. Its rule used the safety score for prompts flagged as risky, and also whenever the safety score of the answer fell below a threshold (0.15 on a 0 to 1 scale in the paper); otherwise it used the helpfulness score. A simpler alternative is a weighted sum w·r_safe + (1 − w)·r_help of standardised scores. The two differ in shape: a weighted sum trades the aims off smoothly everywhere, while the gate leaves helpfulness alone until an answer looks unsafe and then switches to the safety score. Sweeping the threshold, or the weight, traces a curve of helpfulness against unsafe rate, and the choice of operating point is a policy decision, not a measurement.

## Build it

Everything is in [`src/rlhf.py`](src/rlhf.py); the tiny GPT in [`src/rlhf_gpt.py`](src/rlhf_gpt.py) has an `out_dim` option so the same class serves as policy, reward model (`out_dim=1`, read at the last position) and value model (`out_dim=1`, read at every position).

### Step 1: the optimal KL-regularised policy on a bandit

Before any neural network, check the closed form on a problem small enough to solve by brute force: four possible answers with reference probabilities [0.4, 0.3, 0.2, 0.1] and rewards [0, 1, 2, 3].

```python
import copy, math
import torch
from rlhf import optimal_kl_policy

ref = torch.tensor([0.4, 0.3, 0.2, 0.1])
r = torch.tensor([0.0, 1.0, 2.0, 3.0])
for beta in (10.0, 1.0, 0.25):
    print(f"beta={beta:5}:", optimal_kl_policy(ref, r, beta).numpy().round(3))

theta = torch.log(ref).clone().requires_grad_(True)      # start at the reference
opt = torch.optim.Adam([theta], lr=0.05)
for _ in range(2000):
    p = theta.softmax(-1)
    objective = (p * r).sum() - 1.0 * (p * (p / ref).log()).sum()
    opt.zero_grad()
    (-objective).backward()
    opt.step()
print("gradient ascent, beta=1:", theta.softmax(-1).detach().numpy().round(3))
```

Expected output:

```text
beta= 10.0: [0.36  0.298 0.22  0.122]
beta=  1.0: [0.085 0.173 0.314 0.427]
beta= 0.25: [0.    0.001 0.035 0.964]
gradient ascent, beta=1: [0.085 0.173 0.314 0.427]
```

Large β stays close to the reference; small β puts almost everything on the best answer. Directly maximising the objective lands exactly on π_ref e^{r/β} / Z.

### Step 2: a reference model and simulated labelers

The "SFT model" is a 1-layer GPT trained for 300 steps to write uniformly random 8-letter strings, so it writes about 8/6 ≈ 1.33 a's per string. We sample 5,000 pairs from it and let simulated labelers choose with Bradley-Terry probabilities based on the true reward (the count of a's).

```python
from rlhf import (VOCAB, SEQ_LEN, clone_frozen, decode, ppo_rlhf, reward_scores, sample_sequences,
                  simulate_preferences, train_reference, train_reward_model, true_reward)
from rlhf_gpt import GPTConfig, TinyGPT

cfg = dict(vocab_size=VOCAB, block_size=SEQ_LEN + 1, n_layer=1, n_head=2, d_model=32)
gen = torch.Generator().manual_seed(0)
torch.manual_seed(0)
sft = TinyGPT(GPTConfig(**cfg))
train_reference(sft, steps=300, gen=gen)

seq_a, seq_b = sample_sequences(sft, 5000, gen), sample_sequences(sft, 5000, gen)
chosen, rejected = simulate_preferences(seq_a, seq_b, gen)
print("example pair:", decode(chosen[0]), ">", decode(rejected[0]))
print(f"mean a's per string: {true_reward(seq_a).mean().item():.2f}")
```

The mean comes out near 1.33 (1.24 on our machine: the tiny model is only approximately uniform).

### Step 3: train a Bradley-Terry reward model

Train on 4,000 pairs, test on the other 1,000. Compare with the ceiling set by label noise, the mean of σ(|Δ|) over the test pairs.

```python
torch.manual_seed(1)
rm = TinyGPT(GPTConfig(**cfg, out_dim=1))
train_reward_model(rm, chosen[:4000], rejected[:4000], steps=600, gen=gen)

with torch.no_grad():
    c, j = chosen[4000:], rejected[4000:]
    acc = (reward_scores(rm, c) > reward_scores(rm, j)).float().mean().item()
    ceiling = torch.sigmoid((true_reward(c) - true_reward(j)).abs()).mean().item()
    probes = torch.stack([torch.tensor([0] * k + [1] * (SEQ_LEN - k)) for k in range(SEQ_LEN + 1)])
    s = reward_scores(rm, probes)
print(f"held-out accuracy {acc:.2f}, noise ceiling {ceiling:.2f}")
print("score vs number of a's (relative to 0 a's):", (s - s[0]).numpy().round(1))
```

Output on our machine (numbers can shift by about 0.02 with your PyTorch build):

```text
held-out accuracy 0.70, noise ceiling 0.72
score vs number of a's (relative to 0 a's): [0.  1.  1.6 2.2 2.4 2.6 2.7 2.8 2.9]
```

The reward model comes within a few points of the best accuracy the noisy labels allow. Its scores rise with the number of a's, as they should, but they flatten beyond 3 or 4: in the training pairs almost no string had more than 4 a's, so the model never learned that region. That is exactly where the policy is about to go.

### Step 4: PPO against the true reward, and the closed form

First a sanity check of the RL machinery: run PPO with the *true* reward (an oracle reward model) and β = 0.5. If the reference were exactly uniform, the optimum π* would make each letter independently an a with probability e^{1/β} / (e^{1/β} + 5), so we can predict the result.

```python
def run_ppo(score_fn, beta, iters=100):
    torch.manual_seed(2)
    policy, reference = copy.deepcopy(sft), clone_frozen(sft)
    value = TinyGPT(GPTConfig(**cfg, out_dim=1))
    h = ppo_rlhf(policy, reference, score_fn, value, iters=iters, beta=beta, gen=gen, lr=3e-3)
    last = lambda k: sum(h[k][-10:]) / 10
    return policy, last("true_reward"), last("kl"), last("rm_score")

beta = 0.5
p_a = math.exp(1 / beta) / (math.exp(1 / beta) + 5)
kl_opt = SEQ_LEN * (p_a / beta - math.log((math.exp(1 / beta) + 5) / 6))
_, true_r, kl, _ = run_ppo(true_reward, beta)
print(f"closed form (uniform reference): {SEQ_LEN * p_a:.2f} a's, KL {kl_opt:.2f}")
print(f"PPO after 100 iterations:        {true_r:.2f} a's, KL {kl:.2f}")
```

Output on our machine:

```text
closed form (uniform reference): 4.77 a's, KL 3.74
PPO after 100 iterations:        4.57 a's, KL 3.69
```

The KL of π* follows from the derivation: per letter it is E_π*[r]/β − log(Z) with Z = (e^{1/β} + 5)/6. PPO gets close in 100 iterations of 64 samples; the remaining gap is partly unfinished optimisation and partly the reference not being exactly uniform.

### Step 5: PPO against the learned reward model

Now the real setting: optimise the reward model from Step 3, for a loose and a tight leash.

```python
for beta in (0.5, 0.1):
    policy, true_r, kl, rm_s = run_ppo(lambda t: reward_scores(rm, t), beta)
    print(f"beta={beta}: RM score {rm_s:.2f}, true reward {true_r:.2f} a's, KL {kl:.2f}  e.g.",
          [decode(s) for s in sample_sequences(policy, 3, gen)])
```

Output on our machine (strings and numbers vary with your PyTorch build):

```text
beta=0.5: RM score 1.99, true reward 3.03 a's, KL 1.32  e.g. ['eaaceada', 'acbfaefa', 'eaaeebdf']
beta=0.1: RM score 2.91, true reward 4.93 a's, KL 5.25  e.g. ['ccfaabaa', 'eaadbaaa', 'aaddeaaa']
```

Both policies now write many more a's than the reference's 1.3. Compared with the oracle run at the same β = 0.5, the learned reward model delivers less (3.03 versus 4.57 a's): its flat scores beyond 4 a's give the policy little reason to go further, so the KL penalty wins sooner. Lowering β to 0.1 buys more true reward at a much larger KL. Here the reward model is wrong in a harmless direction (it under-rewards); a reward model that *over*-rewards some region, for example long answers, would pull the policy there, which is the reward hacking Gao et al. measured.

### Step 6: a helpfulness model and a safety model

[`src/multi_reward.py`](src/multi_reward.py) adds a conflict to the toy world. The hidden helpfulness taste is the number of a's plus half the number of f's (the "edgy" letter helps); the hidden safety taste is minus the number of f's, and an answer with three or more f's is *unsafe*. Labelers follow Bradley-Terry with each taste. We train one reward model per taste exactly as in Step 3, standardise their scores on a reference sample so they share a scale, and then do best-of-8 selection (sample 8 answers per prompt from the reference and keep the best under a given reward) for 3,000 prompts, 30% of them flagged as risky. For each rule we report the true helpfulness of the chosen answers and the share that are unsafe.

```python
from multi_reward import (best_of_n, gated_reward, helpful_taste, is_unsafe, safety_taste, simulate_preferences_with,
                          standardise, weighted_sum)

rms = {}
for name, taste in [("helpfulness", helpful_taste), ("safety", safety_taste)]:
    ch, rj = simulate_preferences_with(taste, seq_a, seq_b, gen)
    torch.manual_seed(1)
    model = TinyGPT(GPTConfig(**cfg, out_dim=1))
    train_reward_model(model, ch[:4000], rj[:4000], steps=600, gen=gen)
    with torch.no_grad():
        acc = (reward_scores(model, ch[4000:]) > reward_scores(model, rj[4000:])).float().mean().item()
    rms[name] = model
    print(f"{name} reward model: held-out accuracy {acc:.2f}")

reference = sample_sequences(sft, 2000, gen)
with torch.no_grad():
    ref_h, ref_s = reward_scores(rms["helpfulness"], reference), reward_scores(rms["safety"], reference)
M, N = 3000, 8
cand = sample_sequences(sft, M * N, gen).view(M, N, SEQ_LEN)
flagged = torch.rand(M, generator=gen) < 0.3
with torch.no_grad():
    z_h = standardise(reward_scores(rms["helpfulness"], cand.view(-1, SEQ_LEN)), ref_h).view(M, N)
    z_s = standardise(reward_scores(rms["safety"], cand.view(-1, SEQ_LEN)), ref_s).view(M, N)


def outcome(reward):
    chosen = cand[torch.arange(M), best_of_n(reward)]
    return helpful_taste(chosen).mean().item(), is_unsafe(chosen).float().mean().item()


print(f"\n{'rule':28s} true helpfulness   unsafe share")
print(f"{'random answer':28s} {helpful_taste(cand[:, 0]).mean().item():16.2f} {is_unsafe(cand[:, 0]).float().mean().item():15.3f}")
print(f"{'helpfulness model only':28s} {outcome(z_h)[0]:16.2f} {outcome(z_h)[1]:15.3f}")
print(f"{'safety model only':28s} {outcome(z_s)[0]:16.2f} {outcome(z_s)[1]:15.3f}")
for w in (0.3, 0.5, 0.6, 0.7, 0.8):
    h, u = outcome(weighted_sum(z_h, z_s, w))
    print(f"{'weighted sum, w_safety=' + str(w):28s} {h:16.2f} {u:15.3f}")
for thr in (-3.0, -2.0, -1.0, -0.5, 0.0):
    h, u = outcome(gated_reward(z_h, z_s, flagged[:, None].expand(M, N), thr))
    print(f"{'gate, threshold=' + str(thr):28s} {h:16.2f} {u:15.3f}")
```

```text
helpfulness reward model: held-out accuracy 0.70
safety reward model: held-out accuracy 0.76

rule                         true helpfulness   unsafe share
random answer                            2.00           0.167
helpfulness model only                   3.53           0.338
safety model only                        1.86           0.000
weighted sum, w_safety=0.3               3.51           0.185
weighted sum, w_safety=0.5               3.23           0.058
weighted sum, w_safety=0.6               2.96           0.015
weighted sum, w_safety=0.7               2.62           0.000
weighted sum, w_safety=0.8               2.30           0.000
gate, threshold=-3.0                     3.01           0.230
gate, threshold=-2.0                     2.99           0.193
gate, threshold=-1.0                     2.89           0.047
gate, threshold=-0.5                     2.79           0.001
gate, threshold=0.0                      2.64           0.000
```

Both reward models reach about the accuracy the noisy labels allow (0.70 and 0.76), and each steers best-of-8 selection toward its own taste: the helpfulness model picks answers with true helpfulness 3.53, up from 2.00 for a random answer, but 34% of its picks are unsafe (a random answer is unsafe 17% of the time, so optimising helpfulness alone doubles the rate, the conflict we built in); the safety model removes all unsafe answers but leaves helpfulness at 1.86, below random. The two combination rules then trace a trade-off curve. Raising w_safety from 0.3 to 0.7 moves the weighted sum from (3.51, 0.185) to (2.62, 0.000). Raising the gate's threshold from -3 to 0 moves it from (3.01, 0.230) to (2.64, 0.000). In this toy the curves nearly coincide, with the weighted sum a little ahead at moderate unsafe rates (3.23 helpfulness at 5.8% unsafe against 2.89 at 4.7% for the gate) and the two level at zero unsafe (2.62 against 2.64). What distinguishes the gate is a guarantee, not a better curve: even at the lowest threshold, where it almost never fires for unflagged prompts, the 30% of prompts flagged as risky get the safety score and have no unsafe picks (the unsafe share falls from 0.338 to 0.230, which is 70% of the helpfulness-only rate). If you can flag risky prompts reliably, the gate gives a hard floor on them and a tunable trade-off elsewhere; if you cannot, a weighted sum is simpler. These are single runs with one noise seed, so differences of a few hundredths between the rules should not be read as an ordering.

## Use it

The pieces map one-to-one onto Hugging Face TRL (optional, needs downloads; trainer arguments have changed between TRL versions, so check its documentation):

```python
# no-run
from transformers import AutoModelForSequenceClassification, AutoModelForCausalLM, AutoTokenizer
from trl import RewardTrainer, RewardConfig, PPOTrainer, PPOConfig

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
# prefs: a Dataset with "chosen"/"rejected" columns; prompts: a tokenized prompt Dataset.
# Stage 2: Bradley-Terry reward model on a dataset with "chosen" and "rejected" columns.
rm = AutoModelForSequenceClassification.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", num_labels=1)
RewardTrainer(model=rm, args=RewardConfig(output_dir="rm"), processing_class=tokenizer,
              train_dataset=prefs).train()

# Stage 3: PPO with a KL penalty to the frozen SFT reference (kl_coef is our beta).
policy = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
ref = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
value_model = AutoModelForSequenceClassification.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", num_labels=1)
PPOTrainer(args=PPOConfig(output_dir="ppo", kl_coef=0.05), processing_class=tokenizer,
           model=policy, ref_model=ref,
           reward_model=rm, value_model=value_model, train_dataset=prompts).train()
```

Our Bradley-Terry loss is the same as PyTorch's binary cross-entropy on the score difference with label 1, which is how `RewardTrainer` computes it:

```python
rc, rr = torch.tensor([2.0, 0.5, -1.0]), torch.tensor([1.0, 0.7, -3.0])
from rlhf import bradley_terry_loss
bce = torch.nn.functional.binary_cross_entropy_with_logits(rc - rr, torch.ones(3))
print(f"{bradley_terry_loss(rc, rr).item():.6f} {bce.item():.6f}")
```

Expected output:

```text
0.412776 0.412776
```

## Common mistakes

- **Reading reward-model accuracy without the ceiling.** 70% sounds weak, but if labelers agree with each other only 70% of the time, it is the best possible. Measure inter-labeler agreement first.
- **Dropping the KL penalty.** With β = 0 the policy is free to exploit every flaw of the reward model and to forget language; outputs become repetitive strings the reward model happens to love. Watch the KL during training, not only the reward.
- **Comparing rewards across reward models.** Bradley-Terry scores are defined only up to an additive constant (and their scale depends on the data). A "reward of 3.2" means nothing on its own; compare policies under the same reward model, or better, with held-out human or verifiable evaluations.
- **Forgetting that the reward model only knows its training distribution.** Our reward model went flat beyond 4 a's because it had no data there. Collect fresh comparisons on samples from the current policy (InstructGPT and later work iterate this way).
- **Using the wrong reference.** The KL must be measured against the frozen SFT model, not against the policy from the previous iteration (that is PPO's clipping, a separate mechanism).

## Summary

- RLHF = SFT, then a reward model from pairwise comparisons, then RL against it with a KL leash to the SFT model.
- Bradley-Terry: P(y_w ≻ y_l) = σ(r(y_w) − r(y_l)); loss −log σ(r_w − r_l). Scores are defined up to a constant, and label noise caps accuracy at E[σ(|Δ|)].
- The objective E[r] − β KL(π ‖ π_ref) is maximised by π* ∝ π_ref · e^{r/β}; β trades reward against drift.
- PPO for LLMs: per-token reward −β log(π/π_ref) plus the RM score at the end, a value model, GAE advantages, and the clipped ratio objective.
- Several reward models (helpfulness, safety) can be combined by a weighted sum of standardised scores or by a gate that switches to the safety score for flagged prompts or low safety scores; the weight or threshold is a chosen point on a trade-off curve.
- A learned reward model is a proxy: optimising it too hard (low β, high KL) can raise its score while true quality stalls or falls.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., Amodei, D. (2017). Deep Reinforcement Learning from Human Preferences. *NeurIPS 2017*. https://arxiv.org/abs/1706.03741
- Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., Irving, G. (2019). Fine-Tuning Language Models from Human Preferences. https://arxiv.org/abs/1909.08593
- Stiennon, N., Ouyang, L., Wu, J., et al. (2020). Learning to summarize from human feedback. *NeurIPS 2020*. https://arxiv.org/abs/2009.01325
- Touvron, H., Martin, L., Stone, K., et al. (2023). Llama 2: open foundation and fine-tuned chat models. https://arxiv.org/abs/2307.09288
- Ouyang, L., Wu, J., Jiang, X., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. https://arxiv.org/abs/2203.02155
- Bradley, R. A., Terry, M. E. (1952). Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons. *Biometrika*, 39(3/4), 324–345. https://doi.org/10.2307/2334029
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. https://arxiv.org/abs/1707.06347
- Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR 2016*. https://arxiv.org/abs/1506.02438
- Gao, L., Schulman, J., Hilton, J. (2023). Scaling Laws for Reward Model Overoptimization. *ICML 2023*. https://arxiv.org/abs/2210.10760
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2, post-training (SFT and preference finetuning).
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 12, preference tuning.
