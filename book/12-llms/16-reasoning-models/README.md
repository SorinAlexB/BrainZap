# 12.16 Reasoning models and test-time compute

> Track: **Core** · Time: ~75 min · Prerequisites: [12.11 Decoding and sampling](../11-decoding-and-sampling/README.md), [12.14 RLHF](../14-rlhf/README.md), [3.5 Common distributions](../../03-probability-and-statistics/05-common-distributions/README.md), [11.6 Policy gradients](../../11-reinforcement-learning/06-policy-gradients/README.md)
>
> You will be able to: compute exactly how much majority voting over sampled answers helps (and when it hurts), explain chain of thought, outcome and process rewards, and reinforcement learning with verifiable rewards, and run a policy-gradient experiment that shows why step-level feedback learns faster.

**Origin.** Wei et al. (2022) showed that prompting a large language model with worked examples that include intermediate reasoning steps ("chain of thought") greatly improves arithmetic and logic benchmarks; Kojima et al. (2022) found that the single instruction "Let's think step by step" gives much of the effect with no examples. Wang et al. (arXiv 2022, ICLR 2023) added self-consistency: sample many reasoning paths and take the most common final answer. Cobbe et al. (2021) trained verifiers to pick among sampled solutions, and Uesato et al. (2022) and Lightman et al. (2023) compared rewarding only final answers with rewarding each step. In September 2024 OpenAI announced its o1 models, trained with reinforcement learning to reason before answering, and in January 2025 DeepSeek-R1 reported the same recipe in the open, using rule-based rewards ([references](#references)).

## Why this matters

For a fixed model, there are two ways to get a better answer: change the weights (train more, as in [12.8](../08-pretraining-and-scaling-laws/README.md)) or spend more computation at the moment of answering. "Reasoning models" are the second route turned into a product: they generate a long chain of thought before the answer, and they are trained so that this chain actually helps. If you do not know what the extra tokens buy, you will either pay for them where they do nothing (a lookup question) or miss them where they decide the result (multi-step math, code). The same ideas, sampling many candidates and checking them with a program, are also how you make any weaker model more reliable.

## Intuition

A language model produces one token at a time, and each token costs the same fixed amount of computation, whatever the question. A question whose answer needs many sequential steps (multiplying two 5-digit numbers, finding a bug) cannot be done in the few layers that sit between the question and the first answer token. Letting the model write the steps down gives it more computation, and the written steps are also a scratchpad it can read back.

Three levers then follow, all of which spend extra tokens:

1. **Longer reasoning.** One long chain of thought (chain of thought, CoT).
2. **More attempts.** Several independent chains, combined by voting or by a checker.
3. **Training the model to reason well.** Reinforcement learning (RL) on problems whose answers a program can check.

```mermaid
flowchart LR
    q[question] --> s1["sample 1: reasoning, answer A"]
    q --> s2["sample 2: reasoning, answer B"]
    q --> s3["sample 3: reasoning, answer A"]
    s1 --> v{"vote or verifier"}
    s2 --> v
    s3 --> v
    v --> out["final answer: A"]
```

A small example of the second lever. Suppose a solver is right 60% of the time on a yes/no question and its samples are independent. Ask it 3 times and answer with the majority. The majority is right if at least 2 of the 3 answers are right: 0.6³ + 3 · 0.6² · 0.4 = 0.216 + 0.432 = 0.648. Three samples turned 60% into 64.8%. With 15 samples it is 78.7%. If the solver were right only 40% of the time, the same vote would make it worse, and at exactly 50% it would do nothing. Voting does not create knowledge; it removes noise around what the model already tends to say.

## The idea, precisely

**Chain of thought.** The model writes reasoning tokens r₁ … r_m and then an answer a, instead of emitting a directly: it samples from p(r, a | question) and we read off a. Effects: more computation per answer (about m extra forward passes), and a decomposition into steps that are each easier. It helps most on problems that really need several sequential steps and on large models; for questions that need a single lookup it adds cost and sometimes errors. The written reasoning is not guaranteed to be the true cause of the answer: models can write a plausible chain that omits what drove their answer ([Turpin et al. 2023](#references)), so treat it as a useful scratchpad, not a proof.

**Self-consistency.** Sample n chains at temperature above 0 ([12.11](../11-decoding-and-sampling/README.md)), extract the final answer from each, and return the most common one (the **plurality**). Let the solver's final answer have distribution q over K possible answers, with q₀ the probability of the correct one. If the n samples are independent, the counts (c₀, …, c_{K−1}) follow a multinomial distribution:

```text
P(c) = n! / (c₀! c₁! ... c_{K-1}!) · q₀^c₀ q₁^c₁ ... q_{K-1}^c_{K-1}
accuracy(n) = Σ over count vectors c in which c₀ is the largest count:  P(c) / (number of answers tied for the largest count)
```

The division by the number of tied answers means a tie is broken uniformly at random. With two answers and odd n there are no ties, and accuracy(n) = P(Binomial(n, q₀) > n/2). By the law of large numbers the winner converges to the single most probable answer, so:

- accuracy(n) → 1 if the correct answer is strictly the most likely one (q₀ > every other q_k), however small q₀ is;
- accuracy(n) → 0 if some wrong answer is more likely than the correct one.

So voting is not "needs more than 50%". It needs the correct answer to be the mode, and the wrong answers to be spread out rather than all the same mistake. Real samples from one model are also positively correlated (they share the same misconceptions), so real gains are smaller than the independent calculation, which is an upper-bound style estimate.

**Verifiers and best-of-n.** Instead of voting, score each sample with a verifier and keep the best-scored one ([Cobbe et al. 2021](#references)). With a perfect verifier you succeed whenever any sample is right: pass@n = 1 − (1 − p)ⁿ (see [12.19](../19-evaluating-llms/README.md)). A verifier that accepts correct answers with probability tpr (true positive rate) and wrong ones with probability fpr (false positive rate) helps only if tpr > fpr.

**Outcome versus process rewards.** An outcome reward scores only the final answer. It is cheap to get, but it rewards a lucky wrong derivation that lands on the right number, and a failed 30-step solution gives no hint which step failed. A process reward scores each step, which localises the error, but needs step-level labels or a learned **process reward model** (PRM). Uesato et al. (2022) compared the two on grade-school math and Lightman et al. (2023) collected step-level human labels (the PRM800K dataset) and found process supervision gave better verifiers on the MATH benchmark ([references](#references)).

**RL with verifiable rewards (RLVR).** If a program can check the answer (a numeric answer against the key, code against unit tests, a formal proof against a proof checker), the reward needs no learned reward model. That removes the main weak point of [RLHF](../14-rlhf/README.md): a learned reward model that the policy can exploit. The term was popularised by the Tülu 3 report ([Lambert et al. 2024](#references)). DeepSeek-R1-Zero applied it with the GRPO algorithm to a base model, using rule-based accuracy and format rewards and no supervised reasoning data, and the authors report that the response length and the self-checking behaviour grew during training ([DeepSeek-AI 2025](#references)).

**The policy gradient, in one paragraph.** A policy π_θ samples a solution y and receives a reward R(y). The REINFORCE estimator ([Williams 1992](#references)) of the gradient of the expected reward is ∇J = E[ A · ∇_θ log π_θ(y) ], where A = R − b is the **advantage** and the baseline b must not depend on y itself. Any such b leaves the expectation unchanged and only changes the variance. PPO (see [11.7](../../11-reinforcement-learning/07-actor-critic-and-ppo/README.md)) learns a value network to supply b. GRPO ([Shao et al. 2024](#references)) samples G solutions for the same prompt and uses the group itself: Aᵢ = (Rᵢ − mean(R)) / std(R). No value network is needed. In this chapter we use the *leave-one-out* mean (the mean of the other G − 1 rewards) when we want the estimate exactly unbiased, and exercise 5 shows what the plain group mean changes.

**Test-time compute.** The total cost of an answer is roughly (number of samples) × (tokens per sample). Snell et al. (2024) compare spending a fixed inference budget on more samples, on search against a verifier, or on a bigger model, and find that the best choice depends on the difficulty of the question ([references](#references)). The shape you should expect: accuracy rises with compute, with diminishing returns, and the ceiling is set by the verifier or by the correct answer being the mode.

**Tree of thought.** A chain of thought commits to one line of reasoning. *Tree of thought* (Yao et al. 2023) treats each intermediate step as a node in a search tree: a *proposer* suggests k next steps for a partial solution, an *evaluator* scores each resulting partial state (for example "sure", "maybe" or "impossible"), and a search procedure such as breadth-first search with a beam keeps only the best-scoring states for the next level. It costs more model calls than a chain, k·beam per level, but lets the system back out of a bad branch instead of finishing it. A one-prompt approximation, in which a single prompt asks the model to imagine several experts who each write a step and drop out when they find an error (Long 2023 and similar), keeps the idea of branching and pruning inside one generation.

## Build it

The code is in [`src/majority_vote.py`](src/majority_vote.py) (voting and best-of-n, exact and simulated) and [`src/verifiable_rl.py`](src/verifiable_rl.py) (a policy-gradient toy and an answer checker). We use a *simulated noisy solver* instead of a trained model, so every number can be computed exactly and checked.

### Step 1: two answers, exact accuracy

```python
import numpy as np
from majority_vote import (answer_probs, best_of_n_accuracy, binary_majority_accuracy, exact_vote_accuracy,
                           pass_at_n, simulate_vote_accuracy)

for p in (0.6, 0.5, 0.4):
    row = [binary_majority_accuracy(p, n) for n in (1, 3, 5, 9, 15)]
    print(f"p = {p}:", "  ".join(f"n={n}: {a:.4f}" for n, a in zip((1, 3, 5, 9, 15), row)))
```

Expected output:

```text
p = 0.6: n=1: 0.6000  n=3: 0.6480  n=5: 0.6826  n=9: 0.7334  n=15: 0.7869
p = 0.5: n=1: 0.5000  n=3: 0.5000  n=5: 0.5000  n=9: 0.5000  n=15: 0.5000
p = 0.4: n=1: 0.4000  n=3: 0.3520  n=5: 0.3174  n=9: 0.2666  n=15: 0.2131
```

For p = 0.6 and n = 3, the code gives 0.648, the hand calculation from the Intuition section. The p = 0.4 row is the mirror image: a majority of a worse-than-chance solver is a worse-than-chance majority.

### Step 2: many wrong answers, plurality voting

Real questions have many possible wrong answers, and different mistakes give different numbers. Here the solver is right with probability 0.3, and the other 0.7 is spread evenly over 9 wrong answers, so each wrong answer has only 7.8%. We compute the exact accuracy by summing over every count vector, and check it against a simulation of 200,000 votes per row.

```python
probs = answer_probs(p=0.3, k=10)
print(probs.round(3))
rng = np.random.default_rng(0)
print("   n   exact  simulated")
for n in (1, 3, 5, 9, 15):
    print(f"{n:4d}  {exact_vote_accuracy(probs, n):.4f}  {simulate_vote_accuracy(probs, n, 200_000, rng):.4f}")
```

Expected output:

```text
[0.3   0.078 0.078 0.078 0.078 0.078 0.078 0.078 0.078 0.078]
   n   exact  simulated
   1  0.3000  0.2997
   3  0.3467  0.3463
   5  0.4554  0.4547
   9  0.5887  0.5882
  15  0.7341  0.7336
```

A solver that is wrong 70% of the time reaches 73% with 15 votes, because the correct answer is the most common single answer. The simulation agrees with the exact sum to about 0.001, which is the Monte Carlo error at this sample size.

### Step 3: when the mistakes are all the same

Keep p = 0.4 with 5 possible answers but concentrate the wrong probability: `concentration` 0 spreads it evenly, 1 puts all 0.6 on one wrong answer.

```python
for c in (0.0, 0.5, 1.0):
    pr = answer_probs(0.4, 5, concentration=c)
    print(f"concentration {c}: ", [round(float(exact_vote_accuracy(pr, n)), 3) for n in (1, 5, 15)])
```

Expected output:

```text
concentration 0.0:  [0.4, 0.549, 0.78]
concentration 0.5:  [0.4, 0.481, 0.54]
concentration 1.0:  [0.4, 0.317, 0.213]
```

The same single-sample accuracy of 0.4 goes to 0.78 or to 0.21 depending only on how the errors are distributed. This is the main practical warning: voting fixes noise, not bias. A model with a systematic misconception gets worse the more you sample.

### Step 4: a verifier instead of a vote

Pick the sample that a verifier accepts. `best_of_n_accuracy` picks uniformly among accepted samples (or among all samples if none is accepted) and is computed exactly over the four kinds of sample: accepted or rejected, correct or wrong.

```python
p, n = 0.4, 8
print(f"single sample {p:.3f}   pass@{n} {pass_at_n(p, n):.3f}")
for tpr, fpr in [(1.0, 0.0), (0.9, 0.2), (0.8, 0.5), (0.6, 0.6)]:
    print(f"verifier tpr {tpr} fpr {fpr}: best-of-{n} {best_of_n_accuracy(p, n, tpr, fpr):.3f}")
print(f"majority vote of {n+1} with 5 answers: {exact_vote_accuracy(answer_probs(p, 5), n+1):.3f}")
```

Expected output:

```text
single sample 0.400   pass@8 0.983
verifier tpr 1.0 fpr 0.0: best-of-8 0.983
verifier tpr 0.9 fpr 0.2: best-of-8 0.746
verifier tpr 0.8 fpr 0.5: best-of-8 0.516
verifier tpr 0.6 fpr 0.6: best-of-8 0.400
majority vote of 9 with 5 answers: 0.665
```

A perfect verifier reaches pass@8 = 98.3%. A good but imperfect one (accepts 90% of the right answers and 20% of the wrong ones) gets 74.6%; one that accepts right and wrong answers at the same rate gives back exactly the single-sample accuracy 40%. The value of the verifier is the gap between its true and false positive rates. (The majority-vote line uses 9 samples, since an odd n avoids ties, and shows that voting without any verifier can beat a mediocre verifier.)

### Step 5: the policy gradient on a toy reasoning task

A solution has L steps. At step l the policy does the right thing with probability σ(θₗ) (σ is the logistic function) and otherwise makes a mistake. The final answer is right only if every step is right. This is the simplest model of why long reasoning is fragile: with L = 6 steps and every step right 62% of the time, success is 0.62⁶ ≈ 5.7%. First check that the REINFORCE estimator with an outcome reward and a leave-one-out baseline points in the right direction on average, by comparing it with the exact gradient of the success probability Πσ(θₗ), which is (Πσ) · (1 − σ(θₗ)) for each θₗ.

```python
from verifiable_rl import exact_gradient, sample_group, outcome_rewards, advantages, policy_gradient, success_probability

theta = np.array([0.5, -0.5, 1.0, 0.0])
rng = np.random.default_rng(0)
est = np.mean([policy_gradient(theta, a, advantages(outcome_rewards(a)))
               for a in (sample_group(theta, 8, rng) for _ in range(20000))], axis=0)
print("success probability:", round(success_probability(theta), 4))
print("exact gradient:      ", exact_gradient(theta).round(4))
print("REINFORCE (avg 20k): ", est.round(4))
```

Expected output:

```text
success probability: 0.0859
exact gradient:       [0.0324 0.0535 0.0231 0.043 ]
REINFORCE (avg 20k):  [0.0325 0.0531 0.023  0.0428]
```

The two agree to about 0.0005. A single batch of 8 attempts is far noisier than the average of 20,000 batches, which is the real difficulty of RL: the signal is small and the estimate is noisy.

### Step 6: outcome reward versus process reward

Now train six steps from θ = 0 (each step right 50% of the time, so success starts at 1/64 ≈ 1.6%). In each update we sample 16 attempts and do one gradient step with learning rate 0.5. With the outcome reward an attempt gets 1 only if all six steps are right, so most groups contain no success at all and give no signal. With the process reward each step is scored on its own (a perfect step-level verifier). We average the true success probability over 20 seeds.

```python
from verifiable_rl import train

theta0 = np.zeros(6)
for mode in ("outcome", "process"):
    runs = np.array([train(theta0, 300, 0.5, 16, mode, seed) for seed in range(20)])
    print(f"{mode:8}", " ".join(f"@{t}: {runs[:, t-1].mean():.3f}" for t in (1, 50, 100, 200, 300)))
```

Expected output:

```text
outcome  @1: 0.016 @50: 0.033 @100: 0.109 @200: 0.758 @300: 0.909
process  @1: 0.022 @50: 0.738 @100: 0.869 @200: 0.936 @300: 0.958
```

After 50 updates the process-reward policy is at 74% and the outcome-reward policy at 3%. Both get there eventually. The outcome reward learns slowly at first because with a 1.6% success rate a group of 16 usually contains no success, so every advantage is zero. This is why RLVR works best on problems the model can already solve some of the time, and why curricula and filtering by difficulty are common. The toy flatters process rewards: the step verifier here is perfect and steps are independent. Real process reward models are learned, imperfect and can be gamed.

### Step 7: a verifiable reward is just a program

```python
from verifiable_rl import extract_answer, verify_sum

good = "17 + 25: 7 + 5 = 12, write 2 carry 1; 1 + 2 + 1 = 4.\nAnswer: 42"
bad = "17 + 25 is about 40.\nAnswer: 41"
print(extract_answer(good), verify_sum(good, 17, 25), verify_sum(bad, 17, 25), verify_sum("no idea", 17, 25))
```

Expected output:

```text
42 1.0 0.0 0.0
```

The checker reads only the final line, so a rambling completion with no parseable answer gets 0. Format rules like this are how a program turns free text into a reward, and real systems add them deliberately (DeepSeek-R1-Zero had a format reward as well as an accuracy reward).

### Step 8: tree of thought on a number puzzle

[`src/tree_of_thought.py`](src/tree_of_thought.py) implements the 24 game: combine four numbers with + - * / (each used once) to reach 24. A thought is one operation that merges two numbers; there are about 31 legal ones at the start. The scripted `Proposer` suggests k = 4 steps, each drawn from the moves that keep the puzzle solvable with probability `skill` = 0.3 and otherwise from all legal moves, like a model that is right about a third of the time. The `Evaluator` says whether a partial state is still solvable, but with probability `error` its verdict is flipped. Both count their calls. We compare a single chain (always take the first suggestion), the best of n chains with a free final check, and tree-of-thought search with a beam, where n is chosen so that the chains use about as many calls as the tree (a chain takes three proposer calls). One hundred puzzles, one seed.

```python
import random
from tree_of_thought import (Evaluator, Proposer, best_of_chains, expected_calls, make_instances, single_chain,
                             tree_of_thought)

puzzles = make_instances(100, seed=0)
print("one puzzle:", [int(x) for x in puzzles[0]])


def run_tot(beam, error, k=4, skill=0.3, seed=1):
    rng, wins, calls = random.Random(seed), 0, 0
    for s in puzzles:
        prop, ev = Proposer(k, rng, skill), Evaluator(error, rng)
        wins += tree_of_thought(s, prop, ev, beam, rng)
        calls += prop.calls + ev.calls
    return wins / len(puzzles), calls / len(puzzles)


rng = random.Random(2)
chain = sum(single_chain(s, Proposer(1, rng, 0.3)) for s in puzzles) / len(puzzles)
print(f"single chain of thought: success {chain:.2f}  (3 calls)")
print(f"{'method':32s} success  calls")
for beam, error in [(2, 0.0), (2, 0.2), (2, 0.4), (3, 0.2)]:
    ok, calls = run_tot(beam, error)
    n = round(calls / 3)
    rng = random.Random(2)
    ok_n = sum(best_of_chains(s, Proposer(1, rng, 0.3), n) for s in puzzles) / len(puzzles)
    print(f"tree, beam {beam}, evaluator error {error:<4}   {ok:7.2f}  {calls:5.1f}")
    print(f"  best of {n} chains (equal calls)     {ok_n:7.2f}  {3 * n:5d}")
print("expected calls (proposer, evaluator) for k=4, beam 2, depth 3:", expected_calls(4, 2, 3))
```

```text
one puzzle: [9, 8, 7, 5]
single chain of thought: success 0.06  (3 calls)
method                           success  calls
tree, beam 2, evaluator error 0.0       0.79   16.2
  best of 5 chains (equal calls)        0.29     15
tree, beam 2, evaluator error 0.2       0.54   16.6
  best of 6 chains (equal calls)        0.35     18
tree, beam 2, evaluator error 0.4       0.29   16.9
  best of 6 chains (equal calls)        0.35     18
tree, beam 3, evaluator error 0.2       0.70   22.0
  best of 7 chains (equal calls)        0.36     21
expected calls (proposer, evaluator) for k=4, beam 2, depth 3: (5, 12)
```

A single chain succeeds on 6 of 100 puzzles: with a proposer that is right about a third of the time, three right steps in a row are rare. Giving the same number of calls to independent chains (and checking the last number for free) lifts that to 0.29 to 0.36. Spending the calls on a tree is better when the evaluator is good: 0.79 with a perfect one and 0.54 to 0.70 with 20 percent of its verdicts flipped. The tree's advantage comes from pruning, since a state judged hopeless is dropped before more calls are spent on it. It disappears when the evaluator is mostly wrong: at 40 percent error the tree (0.29) falls below the same budget spent on chains (0.35), because pruning then discards good branches. The call counter agrees with the formula within the instances that have fewer legal moves than k (16.2 measured against 17 expected for k = 4, beam 2). These are single runs on 100 puzzles, so the gaps of a few hundredths are not distinguishable; the large ones are. The design lesson is the one from Step 4: a search is only as good as its judge.

### Step 9: which sample do you return, and how fast

Steps 2 and 4 picked an answer by vote or by verifier. Production systems have cheaper options, and a latency question besides. All the code is in [`src/sample_selection.py`](src/sample_selection.py).

**Score rules.** If the model's own probability is the only signal, there are two obvious scores for a sampled answer: its *total* log-probability, and its *average* log-probability per token. The total adds a negative number per token, so any longer answer scores lower, whatever its quality: it selects short answers. The average removes that. In the simulation, six candidates have lengths of 5 to 15 tokens that carry no information about correctness, and the correct ones have a slightly higher per-token log-probability (-0.7 against -0.9 on average, spread 0.15). Each rule picks one candidate; we repeat 3,000 times.

```python
import numpy as np
from sample_selection import (make_candidates, select_by_mean, select_by_total, select_shortest_valid)

for name, sel in [("total log-prob", select_by_total), ("mean log-prob", select_by_mean), ("shortest valid", select_shortest_valid)]:
    rng = np.random.default_rng(0)
    picks = [sel(make_candidates(6, 0.5, rng)) for _ in range(3000)]
    print(f"{name:<15} accuracy {np.mean([c.correct for c in picks]):.3f}   mean length of the chosen answer {np.mean([c.length for c in picks]):.1f}")
```

```text
total log-prob  accuracy 0.688   mean length of the chosen answer 6.7
mean log-prob   accuracy 0.838   mean length of the chosen answer 9.9
shortest valid  accuracy 0.498   mean length of the chosen answer 6.1
```

The total log-probability picks answers of about 6 tokens, below the average length of 10, which is the short-answer bias, and its accuracy (0.69) is well below the 0.84 of the average score, because length noise swamps the real signal. The average per-token score keeps the useful part of the signal and has no length preference. "Shortest valid" ignores probabilities altogether: it is cheap and works when correct answers really are shorter than wrong ones, and here, where length is noise, it returns a random pick (accuracy near 0.5). Choose the heuristic that matches how your task behaves, and measure it on a dev set.

**First valid response.** When n samples run in parallel and any valid one will do, you can return the earliest valid response and discard the rest. Each sample is valid with probability v, independent of its latency, which we model as exponential with mean m (an assumption that keeps the algebra short; [13.14](../../13-llm-and-agent-engineering/14-cost-and-latency/README.md) uses heavier-tailed latencies). Then the probability that no valid response has arrived by time t is (1 - v F(t))^n, with F the latency CDF, and integrating it gives, given that at least one sample is valid,

```text
E[T | some valid] = m * ( sum_{k=1..n} C(n,k) (1-v)^(n-k) v^k / k ) / (1 - (1-v)^n)
```

For v = 1 only the k = n term survives and the formula gives m / n, the mean of the minimum of n exponentials. Check it against a simulation of 200,000 trials.

```python
from sample_selection import expected_first_valid_exponential, simulate_first_valid

print(f"{'n':>3}{'v':>6}{'formula (s)':>13}{'simulated (s)':>15}")
for n, v in [(1, 0.5), (2, 0.5), (4, 0.5), (8, 0.5), (4, 0.2), (8, 0.9)]:
    print(f"{n:>3}{v:>6.1f}{expected_first_valid_exponential(n, v, 10.0):>13.2f}{simulate_first_valid(n, v, 10.0, 200_000, seed=n):>15.2f}")
```

```text
  n     v  formula (s)  simulated (s)
  1   0.5        10.00           9.99
  2   0.5         8.33           8.32
  4   0.5         5.72           5.73
  8   0.5         2.95           2.95
  4   0.2         8.39           8.40
  8   0.9         1.41           1.41
```

With a mean latency of 10 seconds, four samples at validity 0.5 return in about 5.7 seconds instead of 10, eight samples in about 3.0, and eight samples at validity 0.9 in about 1.4. The two columns agree to simulation noise. Cost grows linearly in n (you pay for every sample, including the ones you discard), so this is a trade of money for latency, and a low validity rate makes it much less effective: at v = 0.2 four samples barely help, because the first sample to finish is usually invalid.

## Use it

You rarely implement voting or GRPO yourself. With a model API you call it n times (temperature above 0) and vote; reasoning models expose a budget instead. The sketch below is optional and needs a network and an API key, so it is not run here:

```python
# no-run
from collections import Counter

def self_consistency(ask, question, n=9):
    """`ask(question)` calls any LLM with temperature > 0 and returns its final answer as a string."""
    answers = [ask(question) for _ in range(n)]
    return Counter(answers).most_common(1)[0][0]
```

For RL training, libraries such as Hugging Face TRL provide GRPO trainers where you supply the prompts and a Python function that returns a reward per completion, which is exactly the shape of `verify_sum`. Check the library's current documentation for the exact class and argument names, since they change between versions.

## Common mistakes

- **Voting on text instead of on the extracted answer.** Two correct chains almost never match word for word. Parse the final answer first and normalise it ("42", "42.0" and "forty-two" are one answer).
- **Assuming independence.** Samples from one model share the same misconceptions. The independent-sample numbers in this chapter are the best case; measure the real curve on your own questions.
- **Voting when errors are systematic.** If the wrong answer is more common than the right one, more samples make things worse (Step 3).
- **Trusting a verifier by its average score.** Only tpr − fpr matters, and a learned verifier is weakest on the hard, unusual samples where you need it.
- **Reporting pass@n as if it were the product accuracy.** pass@n assumes you can tell which sample is right; voting and best-of-n cannot.
- **Reading the reasoning text as the explanation.** A chain of thought can be fluent and unfaithful to what actually drove the answer.

## Summary

- Chain of thought spends extra tokens on intermediate steps; it helps on multi-step problems, not on simple lookups.
- Self-consistency returns the plurality of n sampled final answers. With independent samples it converges to the model's most likely answer: right if that is the correct one, wrong if a systematic mistake is more likely.
- For two answers, majority accuracy is P(Binomial(n, p) > n/2): up for p > 0.5, flat at 0.5, down below 0.5.
- A verifier helps only to the extent that its true positive rate exceeds its false positive rate; pass@n is its ceiling.
- Outcome rewards score the final answer; process rewards score each step and localise mistakes at the price of step labels.
- RLVR replaces the learned reward model by a program that checks the answer; GRPO uses the group of samples of one prompt as its own baseline.
- Tree of thought treats steps as nodes: a proposer suggests k continuations, an evaluator scores the partial states and a beam keeps the best. With a good evaluator it beats the same number of independent chains; with a noisy one it can lose to them.
- Test-time compute trades tokens for accuracy, with diminishing returns.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. NeurIPS 2022. arXiv:2201.11903.
- Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., Iwasawa, Y. (2022). Large language models are zero-shot reasoners. NeurIPS 2022. arXiv:2205.11916.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., Zhou, D. (2022). Self-consistency improves chain of thought reasoning in language models. arXiv:2203.11171 (ICLR 2023).
- Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168.
- Uesato, J., Kushman, N., Kumar, R., et al. (2022). Solving math word problems with process- and outcome-based feedback. arXiv:2211.14275.
- Lightman, H., Kosaraju, V., Burda, Y., et al. (2023). Let's verify step by step. arXiv:2305.20050.
- Turpin, M., Michael, J., Perez, E., Bowman, S. R. (2023). Language models don't always say what they think: unfaithful explanations in chain-of-thought prompting. NeurIPS 2023. arXiv:2305.04388.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning 8, 229-256.
- Shao, Z., Wang, P., Zhu, Q., et al. (2024). DeepSeekMath: pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300 (introduces GRPO).
- Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). Tülu 3: pushing frontiers in open language model post-training. arXiv:2411.15124.
- Yao, S., Yu, D., Zhao, J., et al. (2023). Tree of thoughts: deliberate problem solving with large language models. NeurIPS 2023. arXiv:2305.10601.
- Long, J. (2023). Large language model guided tree-of-thought. arXiv:2305.08291.
- Snell, C., Lee, J., Xu, K., Kumar, A. (2024). Scaling LLM test-time compute optimally can be more effective than scaling model parameters. arXiv:2408.03314.
- DeepSeek-AI (2025). DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning. arXiv:2501.12948.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 2 (test-time compute: choosing among sampled outputs).
