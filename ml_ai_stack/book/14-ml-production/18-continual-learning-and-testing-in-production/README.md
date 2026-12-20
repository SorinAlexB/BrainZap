# 14.18 Continual learning and testing in production

> Track: **Deep** · Time: ~85 min · Prerequisites: [14.8 Monitoring and drift](../08-monitoring-and-drift/README.md), [5.6 Experiments and A/B testing](../../05-data-science/06-experiments-and-ab-testing/README.md), [11.1 Multi-armed bandits](../../11-reinforcement-learning/01-bandits/README.md)
>
> You will be able to: measure how fast a model decays on a drifting stream, compare stateless retraining from scratch with stateful incremental updates on accuracy and compute, choose a retraining frequency from a measured value of data freshness, release a model through a canary with automatic rollback, size and read an A/B test for a model change, show why interleaving detects ranking improvements with far fewer users than an A/B test, and route traffic between model variants with a Thompson-sampling bandit.

**Origin.** Learning under concept drift has a long literature ([Widmer and Kubat 1996](#references), surveyed by [Gama et al. 2014](#references)). Online learning with stochastic gradient descent goes back to the perceptron; production continual training was described by Google for ads ([McMahan et al. 2013](#references)) and by many companies since. Controlled experiments online were codified by [Kohavi, Tang and Xu 2020](#references). Interleaving for comparing rankers is [Joachims 2002](#references), team-draft interleaving [Radlinski, Kurup and Joachims 2008](#references); Netflix reported that interleaving needs far fewer users than A/B tests to find the better ranker ([Netflix Technology Blog 2017](#references)). Thompson sampling is [Thompson 1933](#references). Chip Huyen's *Designing Machine Learning Systems* ([Huyen 2022](#references), chapter 9) organises these into continual learning and test-in-production practices; this chapter simulates each one.

## Why this matters

A model is trained on the past and used on the future. When the future drifts, a model that was excellent at launch quietly degrades, and the fix is to retrain, which raises three questions: how often, from scratch or incrementally, and how to make sure the new model is actually better before it takes all the traffic. Offline metrics on a held-out set cannot answer the last question alone, because the held-out set is also from the past, and because user behaviour reacts to the model. Testing in production (shadowing, canaries, A/B tests, interleaving, bandits) is how a team ships model updates often without shipping regressions.

## Intuition

Treat the model like any other piece of software that changes often: build it continuously, test it on real traffic in steps that limit the damage, and keep a fast way back. The difference from software is that the "bug" is usually a small drop in a noisy metric, so each step needs enough traffic to see it, and the right test design can make that traffic a hundred times smaller.

```mermaid
flowchart LR
  stream([Live data and labels]):::client --> trigger{"Retrain when?"}
  trigger -->|"schedule chosen from<br/>measured freshness value"| retrain[Retrain: from scratch on a window,<br/>or update the current model]:::service
  trigger -->|"never"| stale[Static model decays<br/>with drift]:::risk
  retrain --> offline[Offline evaluation<br/>on recent data]:::service
  offline -->|"passes"| shadow[Shadow: score live traffic,<br/>serve nothing]:::service
  shadow --> canary[Canary: 1% → 5% → 25% → 100%]:::service
  canary -->|"error rate above guardrail"| rollback[Automatic rollback]:::risk
  canary --> test{"Is it better<br/>for users?"}
  test -->|"A/B test,<br/>power-sized"| decide[(Ship or drop)]:::data
  test -->|"rankers:<br/>interleaving"| decide
  test -->|"many variants:<br/>bandit routing"| decide
  subgraph prod [Production traffic]
    shadow
    canary
    test
  end
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Retraining keeps the model current; shadowing and canaries catch breakage with little exposure; A/B tests, interleaving and bandits decide whether the change is an improvement.

## The idea, precisely

**Stateless versus stateful retraining.** Stateless retraining fits a new model from scratch on a window of the most recent $W$ days every $T$ days: cost per retrain $\propto W$, and the model forgets anything older than $W$. Stateful training (fine-tuning, online learning) updates the current model with only the new data: cost $\propto$ new data, and old information fades gradually through the learning rate. Both are "continual learning" in the production sense; neither is about catastrophic forgetting in the research sense.

**Value of freshness.** Train on a window ending $\ell$ days before the test day and measure accuracy as a function of $\ell$. The slope of that curve is what a shorter retraining interval buys, to be weighed against compute and the risk of each release.

**Canary.** Route a growing share $s_1 < s_2 < \dots$ of traffic to the new model. At each stage compare a guardrail metric (errors, latency, crash rate) with the old model on concurrent traffic, and roll back automatically if it crosses a threshold, once enough events have been seen to tell signal from noise.

**A/B test.** Users are randomised to control and treatment. For conversion rates $p_A, p_B$ with $n$ users per arm, the pooled two-proportion $z = \frac{\hat p_B - \hat p_A}{\sqrt{\hat p(1-\hat p)(2/n)}}$. To detect an absolute lift $\delta$ at significance $\alpha$ with power $1 - \beta$, $n \approx \frac{(z_{1-\alpha/2}\sqrt{2\bar p(1-\bar p)} + z_{1-\beta}\sqrt{p_A(1-p_A) + p_B(1-p_B)})^2}{\delta^2}$: halving the lift quadruples the users.

**Interleaving.** For rankers A and B, every user sees one merged list. In team-draft interleaving, rounds alternate in random order and each ranker adds its best document not yet shown; a click credits the ranker that contributed the document. Each session yields a within-user preference, so differences between users (some click a lot, some hardly at all) cancel, which is the variance that dominates an A/B test.

**Thompson sampling.** Keep a Beta$(s_k + 1, f_k + 1)$ posterior over each variant's success rate; send each request to the variant with the highest posterior draw. Traffic shifts toward better variants as evidence accumulates, trading the clean inference of a fixed split for less lost reward during the test.

## Build it

The code is in [`src/continual.py`](src/continual.py). The stream is synthetic: 60 days of 500 labelled examples, with a decision boundary that rotates a little every day and, on day 40, a new user segment whose features and behaviour differ.

### Step 1: a static model decays

```python
import numpy as np
from continual import *

stream = drifting_stream()
acc_static, _ = evaluate_policy(stream, "static")
print("days after launch:  ", " ".join(f"{d:5d}" for d in range(0, 53, 4)))
print("static accuracy:    ", " ".join(f"{a:5.3f}" for a in acc_static[::4]))
```

Expected output:

```text
days after launch:       0     4     8    12    16    20    24    28    32    36    40    44    48    52
static accuracy:     0.882 0.870 0.826 0.836 0.802 0.738 0.698 0.676 0.606 0.528 0.546 0.512 0.472 0.458
```

Trained on the first week, the model starts near 90% and loses a little every day as the boundary turns, reaching a coin toss about five weeks after launch; the new segment (from day 33 after launch) pushes it below that. Nothing failed in the serving system: every request got an answer, which is why monitoring for drift ([14.8](../08-monitoring-and-drift/README.md)) and a retraining plan are needed.

### Step 2: retraining policies

Compare retraining from scratch every day on the last 7 days, every week on the last 7 days, every day on the last 30 days, and updating one SGD model incrementally with each new day.

```python
policies = [("static", "static", {}), ("daily, 7-day window", "stateless", {}),
            ("weekly, 7-day window", "stateless", {"every": 7}),
            ("daily, 30-day window", "stateless", {"window": 30}), ("stateful, daily update", "stateful", {})]
print(f"{'policy':24} before jump  after jump  examples processed")
for name, policy, kw in policies:
    acc, processed = evaluate_policy(stream, policy, **kw)
    print(f"{name:24} {acc[:33].mean():11.3f}  {acc[33:].mean():10.3f}  {processed:18,d}")
```

Expected output:

```text
policy                   before jump  after jump  examples processed
static                         0.778       0.518               3,500
daily, 7-day window            0.897       0.925             189,000
weekly, 7-day window           0.881       0.898              28,000
daily, 30-day window           0.853       0.815             672,000
stateful, daily update         0.904       0.939              44,000
```

Daily retraining recovers most of the accuracy and adapts to the new segment within days. Weekly retraining is a few points worse, mostly in the days right after changes. A longer window is *worse* under drift: it averages over boundaries that no longer hold, and costs three and a half times as much. The stateful model is as accurate as daily retraining from scratch at under a quarter of the compute, because each day it processes only the new data. That is the case for stateful training at scale; its costs are harder reproducibility (the model depends on the whole history of updates) and the need to retrain from scratch occasionally when the feature set or architecture changes.

### Step 3: what freshness is worth

Train on a 7-day window that ends `lag` days before the test day, averaged over 30 test days.

```python
for lag, acc in staleness_curve(stream, [1, 3, 7, 14, 21]):
    print(f"model trained on data ending {lag:2d} days before: accuracy {acc:.3f}")
```

Expected output:

```text
model trained on data ending  1 days before: accuracy 0.907
model trained on data ending  3 days before: accuracy 0.892
model trained on data ending  7 days before: accuracy 0.859
model trained on data ending 14 days before: accuracy 0.788
model trained on data ending 21 days before: accuracy 0.721
```

Each extra day of staleness costs about one point of accuracy here. Whether daily retraining is worth it is now an arithmetic question: a point a day times the value of a point, against the compute and release risk of a daily pipeline. Run this experiment on your own data before choosing a schedule; some problems barely drift (staleness costs nothing), others drift by the hour.

### Step 4: a canary with automatic rollback

The old model fails 2% of requests (timeouts, invalid outputs, or a wrong answer caught by a downstream check). Release two candidates through the same ramp.

```python
for name, err in [("healthy candidate (2.1% errors)", 0.021), ("broken candidate (4% errors)", 0.04)]:
    log, outcome = canary_release(0.02, err)
    print(f"{name}: {outcome}")
    for share, n_new, rate_new, rate_old in log:
        print(f"   {share:5.0%} of traffic: {n_new:6d} requests, new error rate {rate_new:.4f}, old {rate_old:.4f}")
```

Expected output:

```text
healthy candidate (2.1% errors): fully released
      1% of traffic:    200 requests, new error rate 0.0250, old 0.0207
      5% of traffic:   1000 requests, new error rate 0.0120, old 0.0203
     25% of traffic:   5000 requests, new error rate 0.0212, old 0.0203
     50% of traffic:  10000 requests, new error rate 0.0226, old 0.0192
    100% of traffic:  20000 requests, new error rate 0.0218, old 0.0200
broken candidate (4% errors): rolled back at 5%
      1% of traffic:    200 requests, new error rate 0.0450, old 0.0207
      5% of traffic:   1000 requests, new error rate 0.0330, old 0.0188
```

At 1% traffic, 200 requests are too few to judge (the minimum-error rule holds the decision); at 5% the broken model's doubled error rate is clear and it is rolled back after only 1,200 users ever saw it. The healthy candidate's slightly higher error rate stays within the guardrail all the way to full release. A canary catches breakage, not small regressions in quality: that needs an experiment sized for the effect.

### Step 5: an A/B test for a model change

A new recommendation model is expected to lift conversion from 5.0% to 5.5%. How many users does the test need, and what does a result look like?

```python
n = sample_size_per_arm(0.05, 0.005)
print(f"users per arm for 80% power at alpha 0.05: {n:,}")
print(f"to detect a 0.25-point lift instead: {sample_size_per_arm(0.05, 0.0025):,}")
for seed in range(3):
    ca, cb, (z, p) = run_ab(0.05, 0.055, n, seed=seed)
    print(f"run {seed}: control {ca / n:.4f}, treatment {cb / n:.4f}, z {z:.2f}, p {p:.4f}")
```

Expected output:

```text
users per arm for 80% power at alpha 0.05: 31,234
to detect a 0.25-point lift instead: 122,124
run 0: control 0.0515, treatment 0.0551, z 1.98, p 0.0480
run 1: control 0.0493, treatment 0.0529, z 2.03, p 0.0419
run 2: control 0.0501, treatment 0.0542, z 2.30, p 0.0213
```

Detecting half a point needs about 31,000 users per arm, and a quarter point four times as many. Even with a real lift and a correctly sized test, about one run in five misses it (that is what 80% power means), and peeking at the p-value every day and stopping at the first p < 0.05 inflates false positives far beyond 5% ([5.6](../../05-data-science/06-experiments-and-ab-testing/README.md)). Fix the sample size in advance, or use a sequential test designed for peeking.

### Step 6: interleaving finds the better ranker with fewer users

The candidate ranker differs from the current one by a single improvement: it moves a highly relevant document into the top three. Users differ a lot (some click everything relevant, some almost nothing). How often does each method pick the better ranker with p < 0.05, over 20 repeated experiments?

```python
rel, ranker_a, ranker_b = make_rankers()
print("top 5 relevance, current:  ", np.round(rel[ranker_a[:5]], 2))
print("top 5 relevance, candidate:", np.round(rel[ranker_b[:5]], 2))
print("method        sessions  correct and significant (of 20)")
for method, sizes in [("ab", [2000, 8000, 32000]), ("interleave", [250, 1000, 4000])]:
    for n_sessions in sizes:
        wins = sum(sessions_to_decide(rel, ranker_a, ranker_b, method, n_sessions, seed=s) for s in range(20))
        print(f"{method:12} {n_sessions:9d}  {wins:2d}")
```

Expected output:

```text
top 5 relevance, current:   [0.64 0.91 0.42 0.8  0.5 ]
top 5 relevance, candidate: [0.64 0.91 0.95 0.8  0.5 ]
method        sessions  correct and significant (of 20)
ab                2000   8
ab                8000  19
ab               32000  20
interleave         250  16
interleave        1000  20
interleave        4000  20
```

Interleaving reaches the right answer most of the time with 250 sessions; the A/B test needs around 8,000 to do as well, roughly thirty times more. The A/B test compares clicks between different users, so it must average away how much people click at all; interleaving asks each user to choose between the two rankers in one list. The catch is that interleaving measures preference between rankings, not business metrics such as revenue or retention, so teams use it to filter many candidates quickly and A/B test the survivors.

### Step 7: routing traffic with a bandit

Three model variants convert at 5%, 6% and 4%. Over 30,000 requests, compare an even split with Thompson sampling.

```python
rates = [0.05, 0.06, 0.04]
for method in ["ab", "thompson"]:
    total, share = route_traffic(rates, 30_000, method)
    print(f"{method:9} conversions {total:5d}, traffic share per variant {np.round(share, 3)}")
print(f"best possible: about {int(0.06 * 30_000)}")
```

Expected output:

```text
ab        conversions  1472, traffic share per variant [0.333 0.333 0.333]
thompson  conversions  1735, traffic share per variant [0.207 0.768 0.026]
best possible: about 1800
```

The even split loses about 300 conversions to the worse variants during the test; Thompson sampling sends most traffic to the best variant once the evidence points to it and loses far less. The price is statistical: unequal, adaptive allocation makes clean effect estimates harder, and a bandit optimises the one reward you give it. Bandits suit choosing among many variants of something low-risk (recommendation models, prompts, ranking tweaks); A/B tests suit decisions that need a trustworthy effect size.

## Use it

None of this needs exotic tools. Feature stores and pipelines (Feast, Tecton, Airflow, Kubeflow, [14.9](../09-mlops-pipelines-and-ci-cd/README.md)) schedule retraining; serving platforms (KServe, Seldon, SageMaker, Vertex AI) support shadow and canary traffic splits; experimentation platforms (GrowthBook, Statsig, Optimizely, in-house systems) run A/B tests with sequential statistics. The statistics are a few lines; statsmodels cross-checks ours:

```python
from statsmodels.stats.proportion import proportions_ztest
z_sm, p_sm = proportions_ztest([1708, 1598], [31234, 31234])
print(f"statsmodels: z {z_sm:.3f}, p {p_sm:.4f}; ours: z {two_proportion_z(1598, 31234, 1708, 31234)[0]:.3f}")
```

Expected output:

```text
statsmodels: z 1.966, p 0.0493; ours: z 1.966
```

For LLM applications the same loop applies with different metrics: prompt and model changes go through offline evals, shadow traffic and staged rollouts ([14.15](../15-llmops/README.md)).

## Common mistakes

- **No retraining plan.** A model that is never retrained decays silently; serving metrics stay green while accuracy falls.
- **Longer windows "for more data".** Under drift, old data teaches the wrong boundary. Measure the window length too.
- **Choosing a schedule without measuring freshness.** Retrain as often as the staleness curve and the costs justify, not by habit.
- **Judging a canary on a handful of events.** Require a minimum number of events before deciding, and compare with concurrent control traffic, not yesterday.
- **Peeking at A/B tests.** Stopping at the first significant p-value inflates false positives; fix the sample size or use sequential tests.
- **Running underpowered tests.** A test sized for a 2-point lift cannot see a 0.5-point lift; "no significant difference" then means "not enough users".
- **Using interleaving or bandits for questions they cannot answer.** Interleaving measures ranking preference, not revenue; bandit allocations bias naive effect estimates.

## Summary

- Drift makes static models decay; retraining on recent data recovers accuracy.
- Stateful updates match daily retraining from scratch at a fraction of the compute; longer windows can hurt under drift.
- Measure the value of freshness (accuracy against staleness) to choose a retraining interval.
- Canaries with guardrails and automatic rollback limit the exposure of broken models.
- A/B tests must be sized in advance: halving the detectable lift quadruples the users.
- Interleaving found a small ranking improvement with about thirty times fewer sessions than an A/B test; bandits lose less reward while choosing among variants.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another in view of the evidence of two samples. *Biometrika*, 25(3-4), 285-294.
- Widmer, G., Kubat, M. (1996). Learning in the presence of concept drift and hidden contexts. *Machine Learning*, 23, 69-101.
- Joachims, T. (2002). Optimizing search engines using clickthrough data. *KDD 2002*.
- Radlinski, F., Kurup, M., Joachims, T. (2008). How does clickthrough data reflect retrieval quality? *CIKM 2008*.
- McMahan, H. B. et al. (2013). Ad click prediction: a view from the trenches. *KDD 2013*.
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M., Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4).
- Netflix Technology Blog (2017). Innovating faster on personalization algorithms at Netflix using interleaving. https://netflixtechblog.com/interleaving-in-online-experiments-at-netflix-a04ee392ec55
- Kohavi, R., Tang, D., Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly. Chapter 9 (continual learning and test in production).
