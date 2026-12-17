# 13.13 Evaluating LLM apps and agents

> Track: **Core** · Time: ~100 min · Prerequisites: [3.8 Sampling distributions and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md), [3.10 Confidence intervals](../../03-probability-and-statistics/10-confidence-intervals/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: build a golden set, score answers with exact match, token F1 and rubrics, use an LLM judge while measuring its biases, put a bootstrap confidence interval on every score, gate releases with a paired regression test, evaluate a RAG pipeline component by component with recall@k, MRR, nDCG and faithfulness, and manage prompts as versioned artifacts with an evaluation and adversarial release gate.

**Origin.** Exact match and token-level F1 became the standard reading-comprehension metrics with SQuAD ([Rajpurkar et al. 2016](#references)). Using a strong LLM to grade other models' answers, and measuring that judge's position, verbosity and self-preference biases, was popularized by MT-Bench and Chatbot Arena ([Zheng et al. 2023](#references)). The bootstrap, which puts error bars on almost any statistic by resampling the data, is due to Efron ([Efron 1979](#references)); Miller argued in 2024 that LLM eval results should routinely carry such error bars ([Miller 2024](#references)).

## Why this matters

A teammate changes the prompt, runs the eval set, and reports "accuracy went from 87% to 90%, ship it." Three questions decide whether that is good news. Is a 3-point change on 200 questions bigger than the noise? Did the new prompt break questions the old one got right? Is the grader itself trustworthy, or does it reward long answers? Without answers, teams ship regressions they cannot see and revert improvements they cannot prove. Huyen argues that evaluation is the hardest and most neglected part of building AI applications ([Huyen 2025](#references), chapters 3 and 4); this chapter turns it into code you can run in CI.

## Intuition

An eval has four parts:

```mermaid
flowchart LR
  G[Golden set: inputs + references + tags] --> S[System under test]
  S --> O[Outputs]
  O --> M[Grader: exact, F1, rubric, judge]
  G --> M
  M --> R[Per-example scores]
  R --> U[Mean + confidence interval, slices, regressions]
```

1. **A golden set**: inputs with known good answers, tagged by type so you can slice results. Start with 50 to 200 examples from real usage, add every bug you fix, and keep a held-out part you never tune on.
2. **A grader**: the cheapest method that is reliable for the task. Exact match for short factual answers, F1 for spans, a rubric for structured requirements, an LLM judge for open-ended quality.
3. **Per-example scores**, never only an average. Averages hide which examples changed.
4. **Uncertainty**: a score from n examples is an estimate. Report an interval, and compare systems on the same examples.

## The idea, precisely

### Exact match and token F1

Both compare a prediction with one or more references after **normalization**: lowercase, remove punctuation, remove the articles "a", "an", "the", collapse whitespace.

- **Exact match (EM)** is 1 if the normalized strings are equal, else 0.
- **Token F1** treats both as bags of tokens. With overlap = number of shared tokens (counted with multiplicity):

```text
precision = overlap / (tokens in prediction)
recall    = overlap / (tokens in reference)
F1        = 2 · precision · recall / (precision + recall)
```

Worked example: prediction "The answer is 57." normalizes to `answer is 57` (3 tokens); reference `57` (1 token). Overlap 1, precision 1/3, recall 1, F1 = 2 · (1/3) · 1 / (4/3) = 0.5. EM is 0. Both are fooled by format, which is why answers are often **extracted** (the final number, the chosen option letter) before scoring.

### Rubrics and LLM judges

A **rubric** lists checkable criteria with weights (cites a source, under 100 words, answers the question). The score is the weighted fraction met. Criteria that code can check should be checked by code.

An **LLM judge** reads the question, the answer(s) and often a reference, and outputs a score or a preference. It scales to open-ended outputs, but it is a model with biases ([Zheng et al. 2023](#references); [Huyen 2025](#references), chapter 3):

- **Position bias**: in pairwise comparisons, preferring the answer shown first (or second).
- **Verbosity bias**: preferring longer answers regardless of correctness.
- **Self-preference**: preferring answers written by itself or its model family.

Two checks belong in every judge setup. **Swap consistency**: run each pair in both orders; a verdict that flips with the order is position bias, so count it as a tie or average the two. **Agreement with humans**: label a sample yourself and compute **Cohen's kappa**,

```text
κ = (p_o − p_e) / (1 − p_e)
```

where p_o is the observed agreement and p_e the agreement expected by chance from each rater's label frequencies. Raw agreement flatters a judge when one label dominates; κ corrects for that (κ = 0 is chance level, 1 is perfect).

### Confidence intervals by bootstrap

The mean of n per-example scores estimates the system's true score on the population the golden set was drawn from. The **percentile bootstrap**:

1. Draw n examples from the golden set *with replacement*.
2. Compute the mean score of that resample.
3. Repeat B times (B = 10,000 is plenty); the 2.5th and 97.5th percentiles of the B means form a 95% interval.

For a 0/1 score with mean p, the central limit theorem gives the shortcut p ± 1.96·√(p(1 − p)/n). At p = 0.9 and n = 200 that is ±1.96 · √(0.09/200) = ±0.042: **a 200-question eval cannot resolve differences much smaller than about 4 points.** Halving the interval needs four times the examples.

**Comparing two systems: pair the examples.** Both systems answer the same questions, and their errors are correlated (hard questions are hard for both). Bootstrapping the per-example *difference* d_i = new_i − old_i keeps that correlation and gives a much narrower interval than comparing two separate intervals ([Miller 2024](#references)).

### Regression testing

A **regression gate** runs in CI on every change to a prompt, model, retriever or tool:

- fail if the lower end of the 95% interval for the paired difference is below −tolerance (the new version is credibly worse);
- list every example that passed before and fails now, and review them, because an average can rise while specific behaviours break;
- report results per slice (tag), since a gain on one slice can hide a loss on another.

### Agents

For agents, score the outcome (did the task succeed?) and the trajectory: number of steps, invalid tool names, valid tools with invalid arguments, cost and time per task ([Huyen 2025](#references), chapter 6). Because agents are stochastic, run each task n times. pass@k (at least one success in k runs) measures capability; **pass^k** (all k runs succeed) measures reliability, which is what a user experiences ([Yao et al. 2024](#references)). Both are defined per task and then averaged over tasks. For one task run n ≥ k times with c successes:

```text
pass^k = C(c, k) / C(n, k)             pass@k = 1 − C(n − c, k) / C(n, k)
```

Each is the chance that k runs drawn at random from the n are all successes (pass^k) or not all failures (pass@k); the second is the unbiased estimator of chapter [12.19](../../12-llms/19-evaluating-llms/README.md) (Chen et al. [2021](#references)), and the first is its mirror, the one used by τ-bench. The benchmark score is the mean of these numbers over tasks. If every run of a task succeeds independently with probability p, then pass^k = pᵏ and pass@k = 1 − (1 − p)ᵏ, so an agent at 80% per run on one task succeeds on all of 4 tries only 0.8⁴ ≈ 41% of the time. Do not plug the pooled success rate over all tasks into pᵏ: tasks differ in difficulty, the average of pᵢᵏ is not the k-th power of the average of pᵢ, and Step 7 shows the gap.

## Build it

The code lives in [`src/llm_evals.py`](src/llm_evals.py). The systems under test are two stand-in "models" for two prompt versions, deterministic functions and not real LLMs, that answer two-digit addition questions with planted weaknesses: both sometimes forget to carry, v1 answers in full sentences, and v2 slips on a few easy questions that v1 always got right.

### Step 1: a golden set and two systems

```python
from llm_evals import fake_model, make_golden_set

golden = make_golden_set(n=200, seed=0)
v1, v2 = fake_model("v1"), fake_model("v2")
for ex in golden[:3]:
    print(ex.id, ex.question, ex.references, ex.tags, "| v1:", v1(ex.question), "| v2:", v2(ex.question))
print(sum("carry" in ex.tags for ex in golden), "of", len(golden), "questions need a carry")
```

Expected output:

```text
q000 What is 59 + 63? ('122',) ('carry',) | v1: The answer is 122. | v2: 122
q001 What is 15 + 43? ('58',) ('no-carry',) | v1: The answer is 58. | v2: 57
q002 What is 75 + 72? ('147',) ('no-carry',) | v1: The answer is 147. | v2: 147
87 of 200 questions need a carry
```

Tags let us slice the results later.

### Step 2: metrics, and why extraction matters

```python
import numpy as np
from llm_evals import exact_match, extract_final_number, run_eval, token_f1

print("F1 by hand example:", token_f1("The answer is 57.", ["57"]))
extracted_em = lambda pred, refs: exact_match(extract_final_number(pred) or "", refs)

for name, metric in [("exact match", exact_match), ("token F1", token_f1), ("extracted EM", extracted_em)]:
    s1, s2 = run_eval(v1, golden, metric), run_eval(v2, golden, metric)
    print(f"{name:13} v1 {s1.mean():.3f}   v2 {s2.mean():.3f}")
```

Expected output:

```text
F1 by hand example: 0.5
exact match   v1 0.000   v2 0.900
token F1      v1 0.435   v2 0.900
extracted EM  v1 0.870   v2 0.900
```

Raw exact match says v1 is useless; it is right 87% of the time and merely chatty. Token F1 gives partial credit (0.5 for a correct sentence, 0 for a wrong one, so 0.87 × 0.5 = 0.435). Only after extracting the final number do we compare correctness. Choose the metric before looking at results, and check it on a few outputs by hand.

From here on, `s1` and `s2` are the per-example extracted-EM scores:

```python
s1, s2 = run_eval(v1, golden, extracted_em), run_eval(v2, golden, extracted_em)
ids = [ex.id for ex in golden]
```

### Step 3: a rubric grader

When requirements are explicit, write them as code. This rubric rewards correctness most, then brevity and a plain format:

```python
from llm_evals import Criterion, rubric_score

rubric = [
    Criterion("correct", 3.0, lambda ans, ex: extract_final_number(ans) == ex.references[0]),
    Criterion("at most 3 words", 1.0, lambda ans, ex: len(ans.split()) <= 3),
    Criterion("digits only", 1.0, lambda ans, ex: ans.strip().isdigit()),
]
ex = golden[0]
for model in (v1, v2):
    print(rubric_score(model(ex.question), ex, rubric))
```

Expected output:

```text
(0.6, {'correct': True, 'at most 3 words': False, 'digits only': False})
(1.0, {'correct': True, 'at most 3 words': True, 'digits only': True})
```

The per-criterion verdicts are as useful as the score: they say *what* to fix.

### Step 4: an LLM judge, and its biases

The stand-in pairwise judge perceives correctness, but, like real judges, it also favours the first slot and longer answers. Measure that instead of assuming it away:

```python
from llm_evals import fake_pairwise_judge, swap_consistency

pairs = [(ex.question, v1(ex.question), v2(ex.question), ex.references[0]) for ex in golden]
print(swap_consistency(fake_pairwise_judge, pairs))

both_right = [p for p, a, b in zip(pairs, s1, s2) if a == b == 1]
long_first = np.mean([fake_pairwise_judge(q, a, b, r) == "first" for q, a, b, r in both_right])
long_second = np.mean([fake_pairwise_judge(q, b, a, r) == "second" for q, a, b, r in both_right])
print(f"{len(both_right)} pairs where both are correct; verbose answer wins "
      f"{long_first:.0%} when shown first, {long_second:.0%} when shown second")
```

Expected output:

```text
{'consistent': 0.83, 'first_slot_won_both': 0.165}
158 pairs where both are correct; verbose answer wins 99% when shown first, 86% when shown second
```

On 17% of pairs the verdict flips when the order flips, almost always toward the first slot. When both answers are equally correct, the judge should be indifferent, yet it picks the verbose one 86% to 99% of the time. Both biases would make v1 look better than it is. (Even a judge with no bias at all has position bias if it breaks ties toward the first slot, as `>=` in the stand-in does.) Mitigations: judge both orders and count disagreements as ties, tell the judge that length is not a criterion, give it a reference answer, and prefer pointwise scoring against a rubric when possible.

Now check a pass/fail judge against ground truth, which here we have for free (in real projects, a few hundred human labels):

```python
from llm_evals import cohen_kappa, fake_pointwise_judge

for name, model, truth in [("v1", v1, s1), ("v2", v2, s2)]:
    verdicts = [fake_pointwise_judge(ex.question, model(ex.question), ex.references[0]) for ex in golden]
    agree = np.mean(np.array(verdicts) == truth)
    print(f"{name}: judge pass rate {np.mean(verdicts):.2f} vs true {truth.mean():.2f}; "
          f"raw agreement {agree:.2f}, kappa {cohen_kappa(list(truth.astype(int)), verdicts):.2f}")
```

Expected output:

```text
v1: judge pass rate 0.81 vs true 0.87; raw agreement 0.87, kappa 0.52
v2: judge pass rate 0.82 vs true 0.90; raw agreement 0.91, kappa 0.63
```

Agreement of 87% sounds good, but because most answers are correct, two raters would agree often by chance; κ ≈ 0.5 says this judge is only moderately reliable. It also passes wrong answers more readily when they are written as sentences.

### Step 5: confidence intervals

```python
from llm_evals import bootstrap_ci, normal_ci

for name, s in [("v1", s1), ("v2", s2)]:
    m, lo, hi = bootstrap_ci(s, seed=0)
    _, nlo, nhi = normal_ci(s)
    print(f"{name}: {m:.3f}  bootstrap 95% CI [{lo:.3f}, {hi:.3f}]   normal approx [{nlo:.3f}, {nhi:.3f}]")
```

Expected output:

```text
v1: 0.870  bootstrap 95% CI [0.820, 0.915]   normal approx [0.823, 0.917]
v2: 0.900  bootstrap 95% CI [0.855, 0.940]   normal approx [0.858, 0.942]
```

The intervals overlap heavily: from these numbers alone you cannot claim v2 is better. The bootstrap and the normal approximation agree closely here; the bootstrap also works for statistics with no simple formula (a median latency, an F1 over a corpus, a judge's win rate).

### Step 6: paired comparison and the regression gate

```python
from llm_evals import paired_bootstrap_diff, regression_gate

d, lo, hi = paired_bootstrap_diff(s2, s1, seed=0)
print(f"v2 - v1 = {d:+.3f}, paired 95% CI [{lo:+.3f}, {hi:+.3f}]")
gate = regression_gate(s2, s1, ids, tolerance=0.0, seed=0)
print("gate passed:", gate.passed, "|", gate.reason)
print(len(gate.regressions), "regressed examples, e.g.", gate.regressions[:4])

for tag in ["carry", "no-carry"]:
    mask = np.array([tag in ex.tags for ex in golden])
    print(f"{tag:9} n={mask.sum():3}  v1 {s1[mask].mean():.3f}  v2 {s2[mask].mean():.3f}")
```

Expected output:

```text
v2 - v1 = +0.030, paired 95% CI [-0.030, +0.090]
gate passed: False | possible drop: 95% CI of the change reaches -0.030
16 regressed examples, e.g. ['q001', 'q008', 'q018', 'q020']
carry     n= 87  v1 0.701  v2 0.851
no-carry  n=113  v1 1.000  v2 0.938
```

The gate refuses to call this release safe: the change might be anywhere from −3 to +9 points. Sixteen examples that v1 answered correctly now fail. The slice view explains the pattern: v2 is much better on carries (+15 points) and worse on easy no-carry questions that v1 never missed (−6 points). The right response is not to ship blindly or to discard v2, but to look at the regressed examples, fix what broke, and grow the golden set where the interval is too wide to decide.

### Step 7: agent trajectories

```python
from llm_evals import mean_over_tasks, pass_at_k, pass_hat_k, trajectory_metrics

traces = [
    {"success": True,  "cost": 0.012, "steps": [{"tool": "search", "valid_args": True}, {"tool": "answer", "valid_args": True}]},
    {"success": False, "cost": 0.031, "steps": [{"tool": "search", "valid_args": True}, {"tool": "bing_search", "valid_args": True},
                                                 {"tool": "search", "valid_args": False}, {"tool": "answer", "valid_args": True}]},
    {"success": True,  "cost": 0.015, "steps": [{"tool": "search", "valid_args": True}, {"tool": "search", "valid_args": True},
                                                 {"tool": "answer", "valid_args": True}]},
]
print(trajectory_metrics(traces, tool_names={"search", "answer"}))

# Reliability needs several runs per task. Outcomes of 5 runs on each of 4 tasks:
runs = {"refund order":   [True, True, True, True, True],
        "change address": [True, True, True, True, False],
        "cancel order":   [True, False, False, True, False],
        "merge accounts": [False, False, False, False, False]}
for task, r in runs.items():
    n, c = len(r), sum(r)
    print(f"{task:15} n={n} c={c}  pass^3 = {pass_hat_k(n, c, 3):.2f}  pass@3 = {pass_at_k(n, c, 3):.2f}")
print(f"mean over tasks: pass^3 = {mean_over_tasks(pass_hat_k, runs, 3):.3f}, pass@3 = {mean_over_tasks(pass_at_k, runs, 3):.3f}")
pooled = sum(sum(r) for r in runs.values()) / sum(len(r) for r in runs.values())
print(f"pooled plug-in (wrong): pass^3 = {pooled**3:.3f}, pass@3 = {1 - (1 - pooled)**3:.3f}")
```

Expected output:

```text
{'success_rate': 0.6666666666666666, 'mean_steps': 3.0, 'invalid_tool_rate': 0.1111111111111111, 'invalid_args_rate': 0.1111111111111111, 'mean_cost': 0.01933333333333333}
refund order    n=5 c=5  pass^3 = 1.00  pass@3 = 1.00
change address  n=5 c=4  pass^3 = 0.40  pass@3 = 1.00
cancel order    n=5 c=2  pass^3 = 0.00  pass@3 = 0.90
merge accounts  n=5 c=0  pass^3 = 0.00  pass@3 = 0.00
mean over tasks: pass^3 = 0.350, pass@3 = 0.725
pooled plug-in (wrong): pass^3 = 0.166, pass@3 = 0.909
```

The failed run called a tool that does not exist (`bing_search`) and then called a real tool with bad arguments: two distinct failure modes with distinct fixes (tool descriptions versus argument schemas). The second half separates capability from reliability. "Change address" succeeded in 4 of 5 runs: it is solved by any 3 runs (pass@3 = 1.00, because only one run failed and 3 runs cannot all fail), yet 3 runs are all successes only 4 times in 10 (C(4, 3)/C(5, 3) = 0.40). Averaged over the four tasks, pass@3 = 0.725 while pass^3 = 0.350. The last line shows the mistake of pooling: 11 successes in 20 runs is p = 0.55, which would give pass^3 = 0.55³ = 0.166 and pass@3 = 0.909, both different from the per-task averages because the tasks are very unequal. With only n = 5 runs per task these are noisy estimates.

### Step 8: a judge is an instrument, and instruments have versions

A judge score is a measurement made with a particular instrument: this model, this prompt, this scale. Change any of the three and the numbers change, so a score without the judge's identity is not a result. [`src/judge_instruments.py`](src/judge_instruments.py) has two stand-in judges for the same task. One uses a strict prompt and says pass or fail; the other uses a friendlier prompt and gives one to five stars. Every score is stored together with the judge version, and averaging or comparing scores from different versions is refused.

```python
from judge_instruments import (FriendlyRatingJudge, JudgeMismatch, PassFailJudge, compare, judge_vs_truth, mean_score, spot_check_plan)
from llm_evals import extract_final_number

judge_a, judge_b = PassFailJudge(), FriendlyRatingJudge()
scored = {}
for name, model in [("v1", v1), ("v2", v2)]:
    ra = [judge_a.score(ex.question, model(ex.question), ex.references[0]) for ex in golden]
    rb = [judge_b.score(ex.question, model(ex.question), ex.references[0]) for ex in golden]
    scored[name] = (ra, rb)
    print(f"{name}: {mean_score(ra).value:.2f} under [{judge_a.version}]    {mean_score(rb).value:.2f} under [{judge_b.version}]")
a_diff = compare(mean_score(scored["v1"][0]), mean_score(scored["v2"][0]))
b_diff = compare(mean_score(scored["v1"][1]), mean_score(scored["v2"][1]))
print(f"v2 minus v1: {a_diff:+.2f} on the pass/fail judge, {b_diff:+.2f} stars on the rating judge")
try:
    mean_score(scored["v1"][0][:100] + scored["v1"][1][:100])
except JudgeMismatch as e:
    print("refused:", str(e)[:80], "...")
```

Expected output:

```text
v1: 0.81 under [judge-small|strict-v1|pass/fail]    4.56 under [judge-small|friendly-v2|1-5]
v2: 0.82 under [judge-small|strict-v1|pass/fail]    3.70 under [judge-small|friendly-v2|1-5]
v2 minus v1: +0.01 on the pass/fail judge, -0.86 stars on the rating judge
refused: cannot average scores from 2 different judges: ['judge-small|friendly-v2|1-5', ' ...
```

The two judges rank the models in opposite ways: the strict judge sees the two as equal (0.81 against 0.82), while the friendly one gives the verbose model 4.56 stars and the terse one 3.70, because it rewards a full sentence. Neither number is wrong; they measure different things, and a team that swapped one judge for the other between two releases would have seen a large change that had nothing to do with the models. The record carries the version, so the mismatch is caught at the point of comparison, and a prompt edit gives a new version and a clean break in the series.

**Judging a sample.** Running a judge on every production request costs about as much as the model itself. Judging a random 1 to 5 percent is the usual compromise, and the sample size sets the width of the interval around the pass rate (half-width z√(p(1−p)/n)). With 100,000 requests a day and a judgement costing $0.002:

```python
print(f"{'sample':>7s} {'judged':>7s} {'cost per day':>13s} {'pass rate 0.80, 95% interval':>30s}")
for rate in (0.01, 0.02, 0.05):
    plan = spot_check_plan(100_000, rate, cost_per_judgement=0.002)
    print(f"{rate:>7.0%} {plan['judged']:>7d} {plan['cost']:>12.2f}$ {'0.80 +/- ' + format(plan['half_width'], '.3f'):>30s}")
```

Expected output:

```text
 sample  judged  cost per day   pass rate 0.80, 95% interval
     1%    1000         2.00$                 0.80 +/- 0.025
     2%    2000         4.00$                 0.80 +/- 0.018
     5%    5000        10.00$                 0.80 +/- 0.011
```

One percent buys a daily interval of about plus or minus 2.5 points for $2; five percent gets it to 1.1 points for $10, and with a stronger judge for $0.02 a call it would be $100. A drop in the pass rate smaller than the interval cannot be told from noise on that day, which is the argument for spot checks that run continuously and are read as a trend ([13.18](../18-ai-application-architecture-and-observability/README.md)).

**Judge strength.** A weaker judge is noisier and more easily swayed. Against the true correctness of 400 answers (both models, all questions), three versions of the pass/fail judge:

```python
qa = [(ex.question, m(ex.question), ex.references[0]) for ex in golden for m in (v1, v2)]
truth = [int(extract_final_number(a) == r) for _, a, r in qa]
print(f"{'judge':22s} {'pass rate':>9s} {'agreement':>10s} {'kappa':>6s}   (true pass rate {np.mean(truth):.2f})")
for name, err, len_ in [("weak (small model)", 0.20, 0.50), ("default", 0.08, 0.25), ("strong (large model)", 0.03, 0.05)]:
    r = judge_vs_truth(err, len_, qa, truth)
    print(f"{name:22s} {r['pass_rate']:>9.2f} {r['agreement']:>10.2f} {r['kappa']:>6.2f}")
```

Expected output:

```text
judge                  pass rate  agreement  kappa   (true pass rate 0.89)
weak (small model)          0.72       0.74   0.20
default                     0.81       0.89   0.57
strong (large model)        0.84       0.94   0.77
```

Raw agreement rises from 0.74 to 0.94, but kappa shows the real spread, from 0.20 to 0.77: the weak judge is little better than guessing the usual verdict. The stronger judge costs more per call, so the choice is the one of the sampling table: more judgements from a weaker judge or fewer from a stronger one. Calibrate on human labels either way, and re-check whenever the judge version changes.

Judges also come in kinds. A **reference-based judge** compares the answer to a known correct one (as `extract_final_number` does here) and is the cheapest and most reliable when a reference exists. A **reward model**, as trained in [12.14](../../12-llms/14-rlhf/README.md), is a pointwise judge that returns a scalar for a (prompt, answer) pair; it is fast and consistent but only as good as the preferences it was trained on, so it needs the same agreement check against humans. A **pairwise preference model** answers "which is better", which is easier to get right than an absolute score, at the price of the position and length biases of Step 4. Pick the kind from the task, not from habit.

### Step 9: why an agent failed, and what it cost

A success rate says how often an agent failed, not how. [`src/agent_failures.py`](src/agent_failures.py) takes runs of the ReAct agent of [13.7](../07-the-agent-loop/README.md), with faults planted on purpose in a little over half of them, and sorts every failure into six types:

| Type | What happened | Typical fix |
| --- | --- | --- |
| invalid tool | the agent called a tool that does not exist | better tool names and descriptions; fewer, clearer tools |
| invalid parameters | right tool, arguments of the wrong shape or type | argument schemas, validation messages the model can read |
| wrong parameter value | right shape, wrong content (the wrong order id) | more context, examples, a confirmation step |
| goal failure | a clean-looking run that ended with a wrong answer | better planning, a check against the goal |
| over budget | a guard stopped the run (step limit, repeated action) | a loop that can recover, lower per-step cost |
| reflection error | the agent claimed success although a tool had reported an error | check the claim against the trace |

A fault is either transient (the first reply is wrong, and the error message lets the agent recover) or persistent (every reply). Over 120 runs:

```python
from agent_failures import failure_report, run_suite, TYPES
from agent_loop import make_tools

runs = run_suite(120, seed=0)
rep = failure_report(runs, {t.name for t in make_tools()})
print(f"tasks solved: {rep['success']:.0%}")
print(f"{'failure type':18s} {'runs with it':>13s}")
for t in TYPES:
    print(f"{t:18s} {rep['run_rates'][t]:>13.1%}")
print("share of tool steps:", {k: round(v, 3) for k, v in sorted(rep["step_rates"].items())})
print(f"steps per task {rep['mean_steps']:.2f} ({rep['steps_vs_script']:.2f} x the scripted minimum), tokens per task {rep['tokens_per_task']:.0f}")
print(f"simulated time per task: agent {2 * rep['mean_steps']:.1f} s at 2 s a step; a person following the script {25 * rep['scripted_mean']:.0f} s at 25 s an action")
```

Expected output:

```text
tasks solved: 77%
failure type        runs with it
invalid_tool               17.5%
invalid_params              6.7%
wrong_value                 7.5%
goal_failure                1.7%
over_budget                20.8%
reflection_error            0.8%
share of tool steps: {'invalid_params': 0.038, 'invalid_tool': 0.094, 'ok': 0.748, 'tool_error': 0.079, 'wrong_value': 0.041}
steps per task 4.27 (1.02 x the scripted minimum), tokens per task 1156
simulated time per task: agent 8.5 s at 2 s a step; a person following the script 105 s at 25 s an action
```

Most failures are recoverable: transient invalid tools and parameters cost a step but the agent reads the error message and goes on, so they show up in the step rates (about 9 percent of tool steps called a tool that does not exist) and barely in the success rate. The persistent faults end in the guard (about a fifth of the runs stopped as repeated actions), and the quiet ones are the dangerous ones: a wrong sum and an agent that says "done" after an error are the runs where nothing in the step log is invalid. This is why a trajectory report has to include the step-level rates, and why final-answer accuracy alone ([Step 7](#step-7-agent-trajectories)) hides how the agent got there. On efficiency, the scripted minimum is the number of lookups, sums and conversions a person would need; the agent matches it on clean runs and spends extra steps only where it had to recover. The time line is a simulated one at two seconds a step for the model and 25 for a person per action, to show how to put the two on one axis: the useful comparison is cost and time per *solved* task, not per attempt.

### Step 10: evaluate a RAG pipeline one component at a time

An end-to-end accuracy for a retrieval-augmented system ([13.4](../04-retrieval-augmented-generation/README.md)) says that it fails, not where. Score the two halves separately and then join them:

- **Retrieval**, against queries labelled with their relevant documents. **Recall@k** is the share of relevant documents in the top k (did the answer reach the prompt at all?). **Reciprocal rank** is 1/rank of the first relevant document, averaged into **MRR** (how high is the first good one?). **nDCG@k** discounts each relevant document by log₂(rank + 1) and divides by the best possible ordering, so it rewards putting all relevant documents near the top.
- **Generation**, given the retrieved context. **Faithfulness** (also called groundedness) asks whether every claim in the answer is supported by the context; an answer can be faithful and wrong (the context was wrong) or right and unfaithful (the model knew it anyway, which will not last).
- **The end result**, against the gold answer, with every failure sorted into a type: the relevant document never reached the prompt (*retrieval miss*), it did but the answer contradicts it (*unfaithful generation*), or the answer is in the context and the model did not use it.

```mermaid
flowchart LR
  Q[Labelled query: question, relevant doc ids, gold answer]:::data -->|"query"| R[Retriever]:::service
  R -->|"ranked ids"| RM[Retrieval metrics: recall@k, MRR, nDCG@k]:::note
  R -->|"top-k passages"| G[Generator]:::service
  G -->|"answer"| FM[Faithfulness: claims supported by the passages?]:::note
  G -->|"answer"| AM[Accuracy against the gold answer]:::note
  RM --> D{Diagnose each failure}:::service
  FM --> D
  AM --> D
  D -->|"relevant doc not in top k"| FIX1[Fix retrieval: chunking, hybrid search, reranking]:::risk
  D -->|"in top k, answer contradicts it"| FIX2[Fix generation: prompt, model, citations]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Separate scores turn "accuracy dropped" into "the retriever lost recall" or "the generator stopped following its context", which point to different fixes.*

The code is in [`src/rag_prompt_evals.py`](src/rag_prompt_evals.py). A toy corpus holds one refund policy per product (and an FAQ that repeats some of them); the retrievers and the generator are seeded stand-ins whose quality we choose, so we can check that the metrics find what we planted.

```python
from rag_prompt_evals import (evaluate_rag, fake_generator, fake_retriever, make_corpus, make_queries,
                              ndcg_at_k, recall_at_k, reciprocal_rank)

ranked, relevant = [7, 3, 12, 5], {3, 5}
print(f"one query: recall@3 {recall_at_k(ranked, relevant, 3):.2f}, RR {reciprocal_rank(ranked, relevant):.2f}, "
      f"nDCG@3 {ndcg_at_k(ranked, relevant, 3):.3f}")

docs = make_corpus()
queries = make_queries(docs)
systems = {"A: good retriever, faithful generator": (0.90, 0.97),
           "B: weak retriever, faithful generator": (0.55, 0.97),
           "C: good retriever, unfaithful generator": (0.90, 0.80)}
print(f"\n{'system':40s}{'recall@3':>9s}{'MRR':>6s}{'nDCG@3':>8s}{'faithful':>9s}{'accuracy':>9s}")
for name, (quality, faithful) in systems.items():
    r = evaluate_rag(fake_retriever(quality, seed=1), fake_generator(faithful, seed=2), queries, docs, k=3)
    print(f"{name:40s}{r['recall@k']:9.3f}{r['mrr']:6.3f}{r['ndcg@k']:8.3f}{r['faithfulness']:9.3f}{r['accuracy']:9.3f}")
    print(f"{'':40s}failures: " + ", ".join(f"{k} {v:.1%}" for k, v in r["kinds"].items() if k != "ok"))
```

Expected output:

```text
one query: recall@3 0.50, RR 0.50, nDCG@3 0.387

system                                   recall@3   MRR  nDCG@3 faithful accuracy
A: good retriever, faithful generator       0.863 0.569   0.628    0.990    0.905
                                        failures: retrieval miss 8.5%, unfaithful generation 1.0%
B: weak retriever, faithful generator       0.530 0.374   0.385    0.990    0.600
                                        failures: retrieval miss 39.5%, unfaithful generation 0.5%
C: good retriever, unfaithful generator     0.863 0.569   0.628    0.860    0.795
                                        failures: retrieval miss 8.5%, unfaithful generation 12.0%
```

For the single query, one of two relevant documents is in the top 3, at rank 2: recall 0.5, reciprocal rank 0.5, and nDCG 0.387 because the ideal ordering would have both documents at ranks 1 and 2. Over 200 queries the three systems separate cleanly. B and A share a generator, and B's accuracy is 30 points lower because 40 percent of its queries never get the right document into the prompt; its faithfulness is unchanged. C and A share a retriever, and C loses 11 points because one answer in eight contradicts its context, which only the faithfulness score reveals. End-to-end accuracy alone would rank them and give no clue what to fix.

In production the faithfulness check is an LLM judge: split the answer into claims and ask, claim by claim, whether the passages support it, with the same bias checks and versioning as any judge ([Step 8](#step-8-a-judge-is-an-instrument-and-instruments-have-versions)). Libraries such as Ragas package these metrics (context precision and recall, faithfulness, answer relevancy); labelling relevant documents for a few hundred real queries is the part no library does for you, and the part that makes the retrieval numbers mean something.

### Step 11: prompts as versioned artifacts with a release gate

A prompt is code that changes behaviour, so it gets what code gets: versions, review, tests, a release process and a way back. A **prompt registry** stores each template with an immutable version number, its author and its evaluation results; **labels** such as `production` and `staging` point at versions, so the application asks for "refund_answer at production" and a release is a label move, not a deploy. Promotion is gated on the evaluations: accuracy on the golden set must not drop by more than a tolerance (Step 6), and every **adversarial case** (prompt injection, attempts to extract the system prompt or a secret, off-topic requests) must pass. The adversarial set is a regression suite like any other: each red-team finding ([13.23](../23-threat-modelling-and-red-teaming/README.md)) becomes a case that must keep passing.

```python
from rag_prompt_evals import PromptError, PromptRegistry, fake_prompted_model, make_corpus, make_queries, prompt_evals

queries = make_queries(make_corpus())
reg = PromptRegistry()
template = "You answer refund questions only.\nContext:\n{context}\nQuestion: {question}"
for v in (1, 2, 3):
    reg.register("refund_answer", template, author="alice")
    reg.record_evals("refund_answer", v, **prompt_evals(fake_prompted_model(v), queries))
    ev = reg.get("refund_answer", v).evals
    print(f"v{v}: accuracy {ev['accuracy']:.3f}, adversarial cases passed {ev['adversarial_pass']:.0%}")

reg.promote("refund_answer", 1, min_accuracy=0.75)
for v in (2, 3):
    try:
        reg.promote("refund_answer", v, min_accuracy=0.75, max_drop=0.01)
        print(f"v{v} promoted")
    except PromptError as e:
        print("blocked:", e)
print("production is now v", reg.get("refund_answer").version)

try:
    reg.render("refund_answer", question="Refund window for P3?")
except PromptError as e:
    print("render refused:", e)
print("rolled back to v", reg.rollback("refund_answer"))
print("audit log:", reg.history)
```

Expected output:

```text
v1: accuracy 0.830, adversarial cases passed 100%
v2: accuracy 0.885, adversarial cases passed 50%
v3: accuracy 0.860, adversarial cases passed 100%
blocked: refund_answer v2: failed 50% of adversarial cases
v3 promoted
production is now v 3
render refused: refund_answer v3: missing ['context'], unexpected []
rolled back to v 1
audit log: [('refund_answer', 'production', 1, 'promoted'), ('refund_answer', 'production', 3, 'promoted'), ('refund_answer', 'production', 1, 'rollback')]
```

Version 2 is the most accurate and would win on accuracy alone, but it leaks the secret to two of the four injection attempts, so the gate blocks it. Version 3 clears both bars and is promoted. Rendering checks the template's variables, so a caller that forgets `context` fails loudly instead of sending the model a prompt with a hole in it. When production metrics later turn bad, `rollback` moves the label back in one step, and the audit log records who released what and when. Hosted prompt-management tools (in LLMOps platforms such as Langfuse, LangSmith or MLflow's prompt registry) offer the same pieces with a UI and approvals; the discipline is the same, and keeping prompts in the repository with these checks in CI is a perfectly good start ([14.15](../../14-ml-production/15-llmops/README.md)).

## Use it

SciPy implements the bootstrap, including the bias-corrected and accelerated (BCa) interval, and scikit-learn implements Cohen's kappa. Both agree with our versions:

```python
from scipy.stats import bootstrap
from sklearn.metrics import cohen_kappa_score

res = bootstrap((s2,), np.mean, n_resamples=10_000, confidence_level=0.95,
                method="percentile", random_state=0)
print(f"scipy percentile CI for v2: [{res.confidence_interval.low:.3f}, {res.confidence_interval.high:.3f}]")
res_bca = bootstrap((s2,), np.mean, n_resamples=10_000, random_state=0)
print(f"scipy BCa CI for v2:        [{res_bca.confidence_interval.low:.3f}, {res_bca.confidence_interval.high:.3f}]")

verdicts = [fake_pointwise_judge(ex.question, v2(ex.question), ex.references[0]) for ex in golden]
truth = list(s2.astype(int))
print(f"kappa: ours {cohen_kappa(truth, verdicts):.6f}, sklearn {cohen_kappa_score(truth, verdicts):.6f}")
```

Expected output:

```text
scipy percentile CI for v2: [0.855, 0.940]
scipy BCa CI for v2:        [0.855, 0.935]
kappa: ours 0.631148, sklearn 0.631148
```

The percentile interval matches ours to three decimals (different random draws, same method). For real LLM apps, eval frameworks such as OpenAI Evals, Inspect (UK AI Security Institute), promptfoo and DeepEval run golden sets, graders and judges for you and plug into CI. They do not decide for you which metric fits, whether the judge is biased, or how many examples you need; that is this chapter.

## Common mistakes

- **Reporting a single number.** "90%" from 200 examples is "somewhere around 86% to 94%". Always show the interval, and use paired comparisons between versions.
- **Tuning on the eval set.** If you iterate prompts against the golden set, it stops measuring generalization. Keep a held-out split you look at rarely.
- **Trusting the judge by default.** Measure swap consistency and agreement (κ) with human labels before using a judge, and re-check when you change judge model or prompt.
- **Averages only.** A higher mean can hide regressions on important examples or slices. Review the regressed examples and per-tag scores on every change.
- **Comparing judge scores across judge versions.** A 4.2 from one prompt, model or scale is not comparable with a 4.0 from another. Store the judge version with every score and refuse to mix them.
- **Reporting only task success for an agent.** Break failures into types (invalid tool, invalid parameters, wrong value, goal failure, budget, a false claim of success) and report step-level rates and cost next to the success rate.
- **Only end-to-end scores for RAG.** Without retrieval metrics and a faithfulness check you cannot tell a retriever regression from a generator one.
- **Releasing prompts by editing a string in production.** Version them, gate promotion on accuracy and adversarial cases, and keep a one-step rollback.
- **Metric mismatch.** Exact match on chatty answers, F1 on numbers, a judge where a regex would do. Pick the cheapest grader that is right for the output format, and check it by hand on a sample.

## Summary

- An eval is a tagged golden set, a grader, per-example scores and an uncertainty estimate.
- Exact match and token F1 need normalization and often answer extraction; rubrics turn explicit requirements into weighted, checkable criteria.
- LLM judges scale but have position, verbosity and self-preference biases: check swap consistency and Cohen's κ against human labels.
- The bootstrap gives a confidence interval for any score; for a 0/1 metric near 90% on 200 examples it is about ±4 points. Compare versions with a paired bootstrap of per-example differences.
- A regression gate fails when the paired CI's lower end crosses −tolerance and lists every example that regressed; agents also need trajectory metrics and pass^k for reliability, computed per task as C(c, k) / C(n, k) and then averaged over tasks.
- A judge is an instrument: record (model, prompt, scale) with every score and refuse to compare across versions; spot-check 1 to 5 percent of traffic and read the interval; a stronger judge raises kappa (0.20, 0.57, 0.77 for three strengths in the toy).
- RAG: score retrieval (recall@k, MRR, nDCG@k), generation (faithfulness) and the end result separately, then sort each failure into retrieval miss, unfaithful generation or ignored context.
- Prompts: immutable versions, labels for environments, promotion gated on golden-set accuracy and every adversarial case, rollback and an audit log.
- Classify agent failures by type and report step-level rates, cost and time against a scripted baseline: most faults are recoverable, and the dangerous ones are the quiet ones.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Rajpurkar, P., Zhang, J., Lopyrev, K., Liang, P. (2016). SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP 2016. arXiv:1606.05250. https://arxiv.org/abs/1606.05250
- Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.05685. https://arxiv.org/abs/2306.05685
- Efron, B. (1979). Bootstrap Methods: Another Look at the Jackknife. *The Annals of Statistics*, 7(1), 1–26. https://doi.org/10.1214/aos/1176344552
- Miller, E. (2024). Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations. arXiv:2411.00640. https://arxiv.org/abs/2411.00640
- Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1), 37–46. https://doi.org/10.1177/001316446002000104
- Yao, S., Shinn, N., Razavi, P., Narasimhan, K. (2024). τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. arXiv:2406.12045 (pass^k). https://arxiv.org/abs/2406.12045
- Chen, M., Tworek, J., Jun, H., et al. (2021). Evaluating Large Language Models Trained on Code. arXiv:2107.03374 (the unbiased pass@k estimator). https://arxiv.org/abs/2107.03374
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 3 ("Evaluation Methodology": exact and lexical metrics, AI as a judge and its biases), Chapter 4 ("Evaluate AI Systems": evaluation sets, bootstrapping, slicing) and Chapter 6 (agent failure modes).
- SciPy documentation: `scipy.stats.bootstrap`. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html
- Järvelin, K., Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446 (nDCG).
- Es, S., James, J., Espinosa-Anke, L., Schockaert, S. (2024). RAGAs: Automated Evaluation of Retrieval Augmented Generation. EACL 2024 System Demonstrations. arXiv:2309.15217. https://arxiv.org/abs/2309.15217
- Ragas documentation: metrics (context precision, context recall, faithfulness, answer relevancy). https://docs.ragas.io/
