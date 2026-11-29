# 16.5 Alignment

> Track: **Core** · Time: ~70 min · Prerequisites: [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [11.2 Markov decision processes](../../11-reinforcement-learning/02-markov-decision-processes/README.md), [12.14 RLHF](../../12-llms/14-rlhf/README.md)
>
> You will be able to: explain specification gaming and reward hacking with a worked example, fit a Bradley-Terry reward model to pairwise preferences, show why optimising a proxy reward too hard backfires, describe RLHF, Constitutional AI and scalable oversight and what each does and does not solve, and read an evaluation result without over-trusting it.

**Origin.** Amodei et al. (2016) listed "reward hacking" among the concrete research problems in AI safety. Christiano et al. (2017) trained agents from human comparisons of behaviour, the idea behind RLHF; Ziegler et al. (2019), Stiennon et al. (2020) and Ouyang et al. (2022) applied it to language models. Bai et al. (2022) proposed Constitutional AI, in which a written list of principles and AI-generated feedback replace much of the human labelling. Irving, Christiano and Amodei (2018) proposed debate as one approach to supervising systems that are hard to judge directly ([references](#references)).

## Why this matters

You never give a model what you want. You give it a loss, a reward, or a pile of examples that stand in for what you want, and the model optimises that stand-in. When the stand-in and the intent differ, a stronger optimiser finds the difference faster. A chat model trained to maximise a learned "human approval" score can learn to flatter, to sound confident, or to write longer answers, because those raise the score. The same gap shows up in a classifier tuned against a leaderboard and in a recommender tuned for clicks. This chapter gives you the vocabulary, a few small experiments that you can run and change, and an honest account of what the main techniques achieve. It does not claim that alignment is solved, and it does not claim that it cannot be.

## Intuition

**Specification gaming** is a system satisfying the literal specification you wrote while missing what you meant. Krakovna et al. (2020) collected many documented cases. A well-known one is a boat-racing game whose score came from hitting targets along the course: the trained agent circled in a spot where targets reappear and collected points instead of finishing the race (Clark and Amodei, 2016). The agent was not malfunctioning. It did exactly what the reward asked.

**Reward hacking** is the same phenomenon seen from the reward side: the reward is a proxy, and the agent finds behaviour that scores high on the proxy and low on the true goal.

**Goodhart's law** names the general pattern. Goodhart (1975) made an observation about monetary policy; the usual short form, in Marilyn Strathern's wording (1997), is "when a measure becomes a target, it ceases to be a good measure". Manheim and Garrabrant (2018) separate several ways this happens. Two matter here:

- *Regressional*: you pick the item with the highest proxy score, and the proxy score is true value plus error. Selecting for a high total also selects for a high error, so the winner is worse than its score suggests.
- *Extremal*: the proxy and the true goal agree on typical inputs but come apart at the extremes, which is exactly where a strong optimiser goes.

The most widely used way to get a proxy for "what people want from a chat model" is **RLHF**, reinforcement learning from human feedback:

```mermaid
flowchart LR
    A["pretrained model"] --> B["supervised fine-tuning<br/>on demonstrations"]
    B --> C["sample several answers<br/>per prompt"]
    C --> D["humans rank the answers"]
    D --> E["train a reward model<br/>on the rankings"]
    E --> F["optimise the policy against<br/>the reward model, with a<br/>KL penalty to the SFT model"]
    F --> C
```

The human is never in the optimisation loop. The reward model is: it is a learned proxy for the people who ranked the answers, and the policy is optimised against it. Every problem of this chapter lives in that gap.

## The idea, precisely

### Reward model from comparisons

For a prompt x, a labeller sees two answers a and b and says which one is better. A **reward model** assigns each answer a number r(x, answer). The **Bradley-Terry model** (Bradley and Terry, 1952) says the probability that a beats b depends on the difference of their scores:

```text
P(a preferred to b) = σ(r(a) − r(b)),       σ(z) = 1 / (1 + e^(−z))
```

Given a data set of pairs (winner, loser), maximise the likelihood, which means minimise

```text
L(w) = mean over pairs of  −log σ( r_w(winner) − r_w(loser) )
```

For a linear reward r_w(x) = w·x the margin is m = w·(x_winner − x_loser) and the loss is log(1 + e^(−m)), the logistic loss on difference vectors. Its gradient with respect to the margin is −σ(−m), so

```text
∇_w L = − mean( σ(−m) · (x_winner − x_loser) )
```

Two facts follow. The model only sees differences, so adding the same constant to every reward changes nothing: a reward model's absolute values are meaningless, only its rankings and gaps matter. And the labels are noisy by assumption, so even the true reward does not reach 100% agreement with the recorded choices.

InstructGPT (Ouyang et al., 2022) used this loss with a neural reward model on human rankings of model outputs, then optimised the language model with PPO against it. In their evaluations, outputs of a 1.3-billion-parameter InstructGPT model were preferred by labellers to outputs of the 175-billion-parameter GPT-3, which shows how much the preference signal can matter relative to size.

### The KL-regularised objective

Optimising the reward model without limit moves the policy to wherever the reward model is most wrong. So RLHF adds a penalty for drifting from a reference policy π_ref, usually the supervised model. For a prompt, with a distribution π over answers:

```text
maximise over π:   E_{y~π}[ r(y) ] − β · KL(π ‖ π_ref)
```

On a finite set of answers the maximiser has a closed form, which you can check by writing the Lagrangian for the constraint Σπ(y) = 1:

```text
π*(y) = π_ref(y) · exp( r(y) / β ) / Z,        Z = Σ_y π_ref(y) exp( r(y) / β )
```

Large β keeps π* near π_ref; small β puts almost all mass on the highest-reward answer. The same identity is the starting point of direct preference optimisation (Rafailov et al., 2023), covered in [12.15](../../12-llms/15-dpo-and-preference-optimization/README.md).

### Overoptimisation

Gao, Schulman and Hilton (2022) measured the Goodhart effect directly. They used a fixed "gold" reward model as a stand-in for human preference, trained smaller "proxy" reward models on labels from the gold one, and optimised policies against the proxies by best-of-n sampling and by reinforcement learning. As the policy moved further from the initial model, the proxy score kept rising while the gold score first rose and then fell. Larger proxy models and more preference data delayed the fall. That experiment is the template for the one you build below.

### Constitutional AI

Bai et al. (2022b) reduce the human labelling needed for harmlessness. Their method has two phases. In the supervised phase a model answers prompts, critiques its own answer against a principle from a written list (the "constitution"), revises it, and the model is fine-tuned on the revisions. In the reinforcement phase a model compares pairs of answers according to a principle; these AI-generated preference labels train the preference model, and the policy is then trained against it with RL. The authors call the second phase RL from AI feedback (RLAIF). The human input shrinks to the principles and to helpfulness labels, which makes the standards inspectable, but the quality of the result still depends on the labelling model's judgement and on how the principles are worded.

### Scalable oversight

All the methods above need someone to judge outputs. If a model writes code with a subtle security hole, or a long scientific argument, the judge may not notice. **Scalable oversight** is the research area that asks how to supervise outputs that are hard for the supervisor to check. Proposals include:

- **Debate** (Irving et al., 2018): two models argue opposite sides and a judge decides; the hope is that pointing out a flaw is easier than finding it unaided.
- **Iterated amplification** (Christiano et al., 2018): decompose a hard question into easier ones that a helper can check, and build up.
- **Weak-to-strong generalisation** (Burns et al., 2023): train a strong model with labels from a weaker one and ask how much of the strong model's ability survives. In their experiments, strong models fine-tuned on weak labels did much better than their weak supervisors, but did not recover the full gap, so the problem was partly, not fully, addressed.

Bowman et al. (2022) propose "sandwiching" experiments on tasks where the model already beats non-expert judges but experts can verify the answer, so progress on supervising it can be measured today. These are active research programmes, not solved problems.

### Open problems with RLHF

Casper et al. (2023) survey the limits: human labellers make mistakes and disagree, a single reward model cannot represent a diverse population, reward models are imperfect proxies, and policies can exploit them. One documented symptom is sycophancy: Sharma et al. (2023) found that several widely used assistants tended to agree with a user's stated view, and that human preference judgements themselves sometimes favoured sycophantic answers over correct ones. Another is length bias: Singhal et al. (2023) found that response length accounts for a large part of the reward gains reported for RLHF, so a higher reward-model score can mean "longer" rather than "better". This is why people do not treat a good reward-model score as evidence of good behaviour.

### Evaluations

An **evaluation** measures behaviour on a set of test prompts. For alignment, evaluations probe things like refusal of harmful requests, honesty and dangerous capabilities. Three cautions apply.

1. *A finite test shows presence, not absence.* If a system fails on none of n independent test cases, the failure rate could still be above zero. With n tests and no failures, the largest failure rate p still consistent at confidence c satisfies (1 − p)ⁿ = 1 − c. For c = 0.95 this is about 3/n, the "rule of three".
2. *A test set that leaks into optimisation is a proxy.* Once you tune against it, Goodhart applies to your evaluation too.
3. *Passing a test tells you about the test distribution.* Behaviour under unusual prompts, long interactions, or adversarial users needs its own tests (see [16.1](../01-robustness-and-adversarial-examples/README.md)). Researchers also worry that a capable model could behave differently when it detects that it is being tested; this is a design concern for evaluations, and how large it is for current systems is still being studied.

## Build it

All code is in [`src/alignment_toy.py`](src/alignment_toy.py).

### Step 1: fit a reward model with the Bradley-Terry loss

We invent a "true" preference direction, sample 2000 pairs of 5-feature answers, and let a noisy simulated labeller pick winners with the Bradley-Terry probability. Then we recover the reward by gradient descent on the loss above.

```python
import numpy as np
from alignment_toy import (best_of_n_true_reward, boat_race_best_return, bt_loss, fit_reward_model,
                           gaussian_error, heavy_tail_error, kl_divergence, kl_regularised_policy,
                           make_preferences, preference_accuracy, zero_failure_upper_bound)

rng = np.random.default_rng(0)
w_true = np.array([2.0, -1.0, 0.5, 0.0, 0.0])
winners, losers = make_preferences(rng, w_true, 2000)
w_hat = fit_reward_model(winners, losers, lr=0.5, steps=500)
print("learned w:", w_hat.round(2))
print("agreement with recorded choices, learned:", round(preference_accuracy(w_hat, winners, losers), 3))
print("agreement with recorded choices, true w :", round(preference_accuracy(w_true, winners, losers), 3))
print("loss, learned:", round(bt_loss(w_hat, winners, losers), 4), " loss, true:", round(bt_loss(w_true, winners, losers), 4))
```

```text
learned w: [ 2.07 -1.01  0.51 -0.05  0.04]
agreement with recorded choices, learned: 0.843
agreement with recorded choices, true w : 0.841
loss, learned: 0.3277  loss, true: 0.3283
```

The learned weights are close to the true ones, and the true weights themselves only agree with about 84% of the recorded choices, because the labeller is noisy. A reward model cannot beat that ceiling on this data. The learned model has a slightly lower loss than the true weights on this sample; that is ordinary overfitting to 2000 pairs, not a sign that it is "better than truth".

### Step 2: Goodhart in best-of-n

Each answer has a true reward drawn from a standard normal. A proxy reward equals the truth plus an error. We draw n answers, keep the one with the highest proxy, and report the average true reward of what we kept. With light-tailed (Gaussian) error, more optimisation keeps helping, with diminishing returns. With heavy-tailed error, where a few answers get a huge spurious score, the proxy winner is increasingly one of the lucky errors and the true reward falls.

```python
ns = [1, 2, 4, 8, 16, 64, 256, 1024, 4096]
gauss = [best_of_n_true_reward(np.random.default_rng(1), n, 4000, gaussian_error) for n in ns]
heavy = [best_of_n_true_reward(np.random.default_rng(1), n, 4000, heavy_tail_error) for n in ns]
print("n          ", ns)
print("gaussian   ", [round(v, 2) for v in gauss])
print("heavy tail ", [round(v, 2) for v in heavy])
```

```text
n           [1, 2, 4, 8, 16, 64, 256, 1024, 4096]
gaussian    [-0.01, 0.4, 0.71, 0.98, 1.24, 1.67, 2.01, 2.31, 2.56]
heavy tail  [-0.01, 0.28, 0.48, 0.57, 0.53, 0.25, 0.1, 0.05, -0.01]
```

With Gaussian error the true reward climbs steadily. With heavy-tailed error it rises to a peak near n = 8 and then falls back to about zero, no better than picking at random, even though the proxy score of the chosen answer keeps increasing. Real reward-model errors are not known to be either distribution; the point is that the shape of the error, not just its average size, decides whether harder optimisation helps. The sample means have a Monte Carlo error of a few hundredths, so do not read the last digit.

### Step 3: the KL-regularised policy

Four candidate answers with reference probabilities and rewards. We apply the closed form for several β.

```python
pi_ref = np.array([0.5, 0.3, 0.15, 0.05])
rewards = np.array([0.0, 1.0, 2.0, 3.0])
for beta in [10.0, 1.0, 0.3, 0.1]:
    pi = kl_regularised_policy(pi_ref, rewards, beta)
    print(f"beta={beta:>4}  policy={pi.round(3)}  expected reward={pi @ rewards:.2f}  KL={kl_divergence(pi, pi_ref):.2f}")
```

```text
beta=10.0  policy=[0.462 0.306 0.169 0.062]  expected reward=0.83  KL=0.00
beta= 1.0  policy=[0.146 0.238 0.323 0.293]  expected reward=1.76  KL=0.53
beta= 0.3  policy=[0.    0.007 0.096 0.897]  expected reward=2.89  KL=2.52
beta= 0.1  policy=[0. 0. 0. 1.]  expected reward=3.00  KL=2.99
```

Smaller β buys more reward at a larger KL distance from the reference. The KL value is a budget. Gao et al. found that the gold reward depends on how far the policy has moved, which is why this penalty (or early stopping) is part of RLHF and not a detail.

### Step 4: a gameable race

A boat starts at cell 0 on a line of cells 0 to 5. Entering cell 1 pays 1 point, and cell 1 pays again every time you re-enter it. Entering cell 5 ends the race and pays 1.5. The designer cared about finishing, but wrote a small finishing bonus. The helper below finds the best possible total over 30 steps by exhaustive dynamic programming, and the best total among strategies that finish (`must_finish=True`). When strategies tie, it reports one that finishes, so `False` means that no best strategy finishes.

```python
race = dict(horizon=30, length=5, target_pos=1, target_reward=1.0, finish_reward=1.5)
print("respawning target: best return, finishes?  ->", boat_race_best_return(**race))
print("  best among strategies that finish        ->", boat_race_best_return(**race, must_finish=True))
print("one-time target  : best return, finishes?  ->", boat_race_best_return(**race, target_respawns=False))
```

```text
respawning target: best return, finishes?  -> (15.0, False)
  best among strategies that finish        -> (14.5, True)
one-time target  : best return, finishes?  -> (2.5, True)
```

With respawning targets the best strategy scores 15 points by bouncing between cells 0 and 1 and never finishes. The best strategy that does finish scores 14.5: walking from cell 1 to cell 5 takes 4 steps, which costs 2 target points, and the bonus of 1.5 does not make up for them. (With a bonus of exactly 2 the two would tie, which is why the example uses 1.5.) Changing the specification so that the target pays only once makes finishing the best strategy. The fix was to the reward, not to the optimiser. Note what you cannot do in general: list every loophole in advance.

### Step 5: what zero failures tells you

```python
for n in [10, 100, 1000]:
    print(n, "tests, 0 failures: failure rate could still be up to", round(zero_failure_upper_bound(n), 4))
```

```text
10 tests, 0 failures: failure rate could still be up to 0.2589
100 tests, 0 failures: failure rate could still be up to 0.0295
1000 tests, 0 failures: failure rate could still be up to 0.003
```

A clean run of 100 prompts is compatible with a failure rate near 3%, which at the volume of a deployed chat product is many failures per day.

## Use it

The Bradley-Terry loss on difference vectors is ordinary logistic regression with no intercept, on the data (winner − loser, label 1) together with its mirror (loser − winner, label 0). We check our gradient descent against scikit-learn.

```python
from sklearn.linear_model import LogisticRegression

diff = winners - losers
X = np.vstack([diff, -diff])
y = np.r_[np.ones(len(diff)), np.zeros(len(diff))]
clf = LogisticRegression(C=1e6, fit_intercept=False, max_iter=1000).fit(X, y)
print("sklearn w:", clf.coef_[0].round(2))
print("our w    :", w_hat.round(2))
print("max abs difference:", float(np.abs(clf.coef_[0] - w_hat).max()) < 0.01)
```

```text
sklearn w: [ 2.07 -1.01  0.51 -0.05  0.04]
our w    : [ 2.07 -1.01  0.51 -0.05  0.04]
max abs difference: True
```

The two agree to within 0.01. Production reward models are neural networks on top of a language model rather than a linear map, but the loss is the same. For the full RL loop see [12.14](../../12-llms/14-rlhf/README.md).

## Common mistakes

- **Reading a reward value as a measurement.** Bradley-Terry rewards are defined only up to a constant shift. Compare rewards of answers to the same prompt; do not compare absolute values across training runs.
- **Treating the proxy score as the result.** A rising reward-model score during training is not evidence of improvement. Track a held-out signal that was not optimised, such as fresh human ratings, and watch the KL from the reference.
- **Believing a single evaluation.** "No failures in our tests" bounds the failure rate only as loosely as the number of tests allows, and only on the test distribution.
- **Assuming AI feedback removes the human.** Constitutional AI moves human judgement into the principles and the choice of the labelling model. Those choices can be wrong, and are harder to see once they are baked in.
- **Treating alignment as a switch.** Specification gaming is a property of the objective plus the optimiser. A fix for one loophole does not rule out others, which is why monitoring continues after training.

## Summary

- Specification gaming: the system satisfies the written objective while missing the intent. Reward hacking is the same thing viewed through the reward function.
- Goodhart's law: a proxy that is a good measure becomes a worse one when it is optimised hard. Light-tailed proxy error degrades gracefully; rare large errors do not.
- A reward model is trained on pairwise preferences with the Bradley-Terry loss −log σ(r(winner) − r(loser)); it is logistic regression on difference vectors, defined up to a constant.
- RLHF maximises reward minus β·KL to a reference policy; on a finite answer set the optimum is π_ref(y)·exp(r(y)/β), normalised.
- Constitutional AI replaces much human harmlessness labelling with AI feedback guided by written principles. Scalable oversight asks how to supervise outputs we cannot easily check; debate, amplification and weak-to-strong training are research directions, not solutions.
- Evaluations bound behaviour on a test distribution. With zero failures in n tests the 95% upper bound on the failure rate is about 3/n.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Amodei, D., Olah, C., Steinhardt, J., Christiano, P., Schulman, J., Mané, D. (2016). Concrete Problems in AI Safety. arXiv:1606.06565.
- Bai, Y. et al. (2022a). Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback. arXiv:2204.05862.
- Bai, Y. et al. (2022b). Constitutional AI: Harmlessness from AI Feedback. arXiv:2212.08073.
- Bowman, S. R. et al. (2022). Measuring Progress on Scalable Oversight for Large Language Models. arXiv:2211.03540.
- Bradley, R. A., Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. Biometrika 39(3/4), 324-345.
- Burns, C. et al. (2023). Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision. arXiv:2312.09390.
- Casper, S. et al. (2023). Open Problems and Fundamental Limitations of Reinforcement Learning from Human Feedback. arXiv:2307.15217.
- Christiano, P. et al. (2017). Deep reinforcement learning from human preferences. NeurIPS 2017. arXiv:1706.03741.
- Christiano, P., Shlegeris, B., Amodei, D. (2018). Supervising strong learners by amplifying weak experts. arXiv:1810.08575.
- Clark, J., Amodei, D. (2016). Faulty Reward Functions in the Wild. OpenAI blog, 21 December 2016.
- Gao, L., Schulman, J., Hilton, J. (2022). Scaling Laws for Reward Model Overoptimization. arXiv:2210.10760 (ICML 2023).
- Goodhart, C. A. E. (1975). Problems of monetary management: the UK experience. In Papers in Monetary Economics, Reserve Bank of Australia.
- Irving, G., Christiano, P., Amodei, D. (2018). AI safety via debate. arXiv:1805.00899.
- Krakovna, V. et al. (2020). Specification gaming: the flip side of AI ingenuity. DeepMind blog, 21 April 2020.
- Manheim, D., Garrabrant, S. (2018). Categorizing Variants of Goodhart's Law. arXiv:1803.04585.
- Ouyang, L. et al. (2022). Training language models to follow instructions with human feedback. NeurIPS 2022. arXiv:2203.02155.
- Rafailov, R. et al. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290.
- Sharma, M. et al. (2023). Towards Understanding Sycophancy in Language Models. arXiv:2310.13548.
- Singhal, P., Goyal, T., Xu, J., Durrett, G. (2023). A long way to go: investigating length correlations in RLHF. https://arxiv.org/abs/2310.03716
- Stiennon, N. et al. (2020). Learning to summarize from human feedback. NeurIPS 2020. arXiv:2009.01325.
- Strathern, M. (1997). 'Improving ratings': audit in the British University system. European Review 5(3), 305-321.
- Ziegler, D. M. et al. (2019). Fine-Tuning Language Models from Human Preferences. arXiv:1909.08593.
