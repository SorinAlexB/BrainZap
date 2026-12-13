# 17.2 How to read a paper

> Track: **Core** · Time: ~75 min · Prerequisites: [3.8 Sampling distributions and the bootstrap](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md), [3.10 Confidence intervals](../../03-probability-and-statistics/10-confidence-intervals/README.md), [3.11 Hypothesis testing and p-values](../../03-probability-and-statistics/11-hypothesis-testing/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: read a machine learning paper in three passes, locate its claim and the evidence for it, check whether a reported improvement is larger than the noise in the experiment, and say what a given venue (arXiv, a conference, a journal) does and does not guarantee.

**Origin.** The three-pass method is from S. Keshav, "How to Read a Paper", ACM SIGCOMM Computer Communication Review 37(3), 83-84 (2007). The statistical checks below are older: the bootstrap is Efron (1979), the Wilson interval is Wilson (1927), the paired test for classifiers is McNemar (1947), and Dietterich (1998) argued for using such tests when comparing learning algorithms.

## Why this matters

Almost everything in this book beyond the classics came from a paper, and the field moves faster than textbooks. A paper is an argument, not a fact: it claims that a method improves something, and offers tables as evidence. Some claims hold, some hold only under the authors' exact setup, and some are noise. A reader who can find the claim in five minutes and then test the evidence is far more useful than one who can recite abstracts. The skill is also cheap to practise, because most of it is arithmetic you can run.

## Intuition

Do not read a paper like a novel, from the first word to the last. Read it in passes of increasing depth and stop as soon as you have what you need. Most papers should end after the first pass.

```mermaid
flowchart LR
    A[Pass 1: 5 to 10 min<br/>bird's-eye view] -->|worth more time?| B[Pass 2: up to an hour<br/>content, not details]
    B -->|need to build on it or review it?| C[Pass 3: hours<br/>re-create the paper]
    A -->|no| X[Stop and file it]
    B -->|no| X
```

The questions you carry through all passes: what exactly is claimed, what evidence supports it, and would the evidence look any different if the claim were false?

## The idea, precisely

### The three passes (Keshav 2007)

**Pass 1, a bird's-eye view, about five to ten minutes.** Read the title, abstract and introduction, then the section and subsection headings (ignore the body), then the conclusions, then glance at the references and tick the ones you know. Afterwards you should be able to answer Keshav's "five Cs":

- **Category.** What type of paper is it: a new method, an analysis, a dataset, a survey, a system?
- **Context.** Which other papers is it related to, and what background does it assume?
- **Correctness.** Do the assumptions look valid?
- **Contributions.** What does it add?
- **Clarity.** Is it well written?

**Pass 2, content but not details, up to about an hour.** Read with more care, but skip proofs and implementation details. Look hard at the figures, tables and axes: are the curves labelled, are there error bars, are the comparisons fair? Mark the references you want to read next. After this pass you should be able to summarise the paper's main thrust, with evidence, to someone else.

**Pass 3, re-create it.** To understand a paper in depth, Keshav says, you try to virtually re-implement it: make the same assumptions and see whether you reach the same results and the same pitfalls. He estimates that this takes a beginner several hours and an experienced reader about an hour. In ML the virtual part can be literal: [17.3](../03-reproducing-a-paper/README.md) is about running it.

### The anatomy of an ML paper

Most ML papers follow the same order, and each part answers one question.

| Part | What to extract |
|---|---|
| Abstract | The claim in a few sentences. Note any number and what it is measured on. |
| Introduction | The problem, why existing work falls short, and a list of contributions. The contributions list is the checklist you will hold the experiments to. |
| Related work | Where the authors place themselves. Absent baselines here are often absent in the tables, too. |
| Method | The new thing, with notation. First-pass reading can skip it. |
| Experiments | Datasets, metrics, baselines, hyperparameters, and the main results table. |
| Ablations and analysis | What happens when each component is removed or changed. |
| Limitations and conclusion | What the authors admit. Read it early. |
| Appendix | Often where the training details, the full hyperparameters and the honest failures live. |

### Reading tables and ablations critically

A results table says that method A scored higher than method B on some benchmark. Whether that matters depends on questions the table may not answer:

1. **Is the difference larger than the noise?** A test set of n examples gives an accuracy with a standard error of about √(p(1−p)/n), and training with a different random seed changes the result again. A single number with no interval, standard deviation or number of runs cannot tell you.
2. **Were the baselines tuned as hard as the new method?** A new method with a hyperparameter search against a baseline with default settings is not a fair comparison.
3. **Was the test set used to make choices?** If the authors picked checkpoints, hyperparameters or the best of several runs by looking at test scores, the reported number is optimistically biased. The proper split is described in [6.6](../../06-classical-ml/06-evaluation-metrics/README.md) and [7](../../07-statistical-learning-theory/README.md).
4. **Is the metric the one the claim is about?** An improvement on one metric on one benchmark is not a general improvement.
5. **Is the test set sound?** Benchmarks can contain label errors and can leak into training data; see [12.19](../../12-llms/19-evaluating-llms/README.md).
6. **Does the ablation isolate the claim?** An ablation removes or replaces one component at a time and re-measures. If a paper claims component X is responsible for the gain, look for the row where only X was removed. Changing two things at once proves nothing about either.

These concerns are documented in the research literature. Henderson et al. (2018) showed in deep reinforcement learning that results varied substantially across random seeds and implementations; Dodge et al. (2019) argued that reporting only the best result hides how much tuning effort was spent and proposed reporting the expected best validation result as a function of the tuning budget; Lipton and Steinhardt (2018) discussed several recurring problems in ML scholarship, including a failure to identify which component caused a gain.

### Where papers live: arXiv, conferences, journals

**arXiv** is a preprint server started by Paul Ginsparg in 1991 (originally for high-energy physics). Anyone eligible to submit can post a paper there, and what it checks is largely about format and scope, not correctness. A paper on arXiv has not been refereed unless it says where it was accepted. Papers get versions (v1, v2, ...) and the later ones may fix errors, so cite the version you read.

**Peer review** at ML conferences (for example NeurIPS, ICML and ICLR) and journals means that other researchers, usually a handful, read the submission and advise acceptance or rejection. It filters out some errors and weak work, but reviewers rarely re-run the experiments. It is better read as "a few experts thought this was worth publishing" than as "this is true". An accepted paper can be wrong, and an arXiv-only paper can be excellent: the scaling-law paper of Kaplan et al. (2020, arXiv:2001.08361) and the GPT-4 technical report (arXiv:2303.08774) are widely cited and exist as arXiv documents, not as refereed papers. (Most of the influential papers in [17.1](../01-history-of-ai/README.md), such as the Transformer, ResNet and BERT, have both an arXiv version and a refereed one.)

Practical rules: check the date (a paper from 2019 may be superseded), check whether the code and data are released, read the authors' later corrections, and look at who cites the paper and why, because follow-up work often reports whether the result held.

### Reproducing a claimed improvement, in the small

You cannot re-train a large model for every paper, but you can often recompute the statistic. Suppose a paper reports a classifier at 91.8% accuracy against a baseline at 91.2% on a test set of 2,000 examples. Three small calculations tell you how much that 0.6 points means.

**A confidence interval for each accuracy.** The Wilson interval for k correct out of n is the set of p for which the score test |p̂ − p| / √(p(1−p)/n) ≤ z does not reject. With p̂ = k/n and z = 1.96 for about 95% coverage:

```text
centre = (p̂ + z²/(2n)) / (1 + z²/n)
half   = z · sqrt( p̂(1−p̂)/n + z²/(4n²) ) / (1 + z²/n)
interval = [centre − half, centre + half]
```

It behaves better than the textbook p̂ ± z·√(p̂(1−p̂)/n) when n is small or p̂ is near 0 or 1.

**A paired test.** Both models were scored on the same examples, so the right comparison uses only the examples on which they disagree. Let b be the number of examples A gets right and B wrong, and c the reverse. If the two models were equally good, each disagreement would be equally likely to favour either, so, conditional on the b + c disagreements, b is Binomial(b + c, 1/2). The exact two-sided p-value is min(1, 2·P(X ≤ min(b, c))) with X ~ Binomial(b + c, 1/2). This is the exact form of McNemar's test.

**A paired bootstrap.** Resample the test examples with replacement, recompute the difference of accuracies each time, and take the 2.5th and 97.5th percentiles ([3.8](../../03-probability-and-statistics/08-sampling-and-bootstrap/README.md)). Resampling whole examples keeps the pairing.

A p-value or interval says whether a difference is distinguishable from test-set sampling noise. It does not capture variation from training seeds, which needs several runs, nor whether the benchmark matters.

## Build it

Code is in [`src/paperstats.py`](src/paperstats.py).

### Step 1: a first-pass outline extractor

Pass 1 starts with the section headings. This function pulls numbered headings from raw paper text, for example pasted from a PDF. It is a convenience, not a PDF parser, and it will miss unnumbered headings and some layouts.

```python
from paperstats import outline

text = """A Toy Paper About Widgets
Abstract
We propose a widget. It beats the baseline.
1 Introduction
Widgets matter.
2 Related Work
Others made gadgets.
3 Method
3.1 The widget layer
3.2 Training details
4 Experiments
4.1 Main results
4.2 Ablation study
5 Conclusion
We showed that widgets work.
"""
for number, title in outline(text):
    print(number, title)
```

```text
1 Introduction
2 Related Work
3 Method
3.1 The widget layer
3.2 Training details
4 Experiments
4.1 Main results
4.2 Ablation study
5 Conclusion
```

Reading only this list tells you the paper has a main-results section and an ablation section, which is where the evidence for the claim will be.

### Step 2: put an interval on each reported number

The text above is invented. The numbers that follow are also invented for teaching: model A is the baseline and model B the proposed method, both scored on the same 2,000 test examples.

```python
from paperstats import wilson_interval

for name, k, n in [("A", 1824, 2000), ("B", 1836, 2000)]:
    lo, hi = wilson_interval(k, n)
    print(f"model {name}: {100 * k / n:.1f}%  95% CI [{100 * lo:.1f}, {100 * hi:.1f}]")
```

```text
model A: 91.2%  95% CI [89.9, 92.4]
model B: 91.8%  95% CI [90.5, 92.9]
```

The intervals overlap heavily. Overlap is only a rough hint, though, because the two models were tested on the same examples, which the next step uses.

### Step 3: the paired test and paired bootstrap

We build per-example outcomes from the agreement pattern: both right, only A right, only B right, neither. Then we compare the 2,000-example test set with a 10,000-example one that has the same accuracies (91.2% and 91.8%) and a similar share of examples on which the two models disagree.

```python
from paperstats import mcnemar_exact, outcomes_from_counts, paired_bootstrap_diff

settings = {"n=2000": (1764, 60, 72, 104), "n=10000": (8870, 250, 310, 570)}
for label, (both, a_only, b_only, neither) in settings.items():
    a, b = outcomes_from_counts(both, a_only, b_only, neither)
    diff, lo, hi = paired_bootstrap_diff(b, a, seed=0)
    p = mcnemar_exact(a_only, b_only)
    print(f"{label}: A={a.mean():.3f} B={b.mean():.3f}  diff={100 * diff:.2f} pts  "
          f"bootstrap CI [{100 * lo:.2f}, {100 * hi:.2f}]  McNemar p={p:.4f}")
```

```text
n=2000: A=0.912 B=0.918  diff=0.60 pts  bootstrap CI [-0.55, 1.70]  McNemar p=0.3384
n=10000: A=0.912 B=0.918  diff=0.60 pts  bootstrap CI [0.13, 1.06]  McNemar p=0.0126
```

The same 0.6-point gain is compatible with no improvement at all on 2,000 examples (the interval includes 0 and p is about 0.34), and is statistically distinguishable from zero on 10,000. Test-set size is part of the evidence, and a paper that does not state it leaves you unable to judge. How many examples would you need for a 95% interval on a 90% accuracy to be within half a point either way?

```python
from paperstats import required_test_size

print(required_test_size(0.9, 0.005))
```

```text
13830
```

### Step 4: seeds, and the cost of reporting the best run

Test-set noise is one source of variation. Another is the training run itself. Suppose five runs of a method with different seeds give these accuracies (again invented):

```python
import numpy as np
from paperstats import best_of_k_inflation, mean_ci_t

runs = np.array([91.9, 91.2, 92.4, 91.5, 91.0])
m, lo, hi = mean_ci_t(runs)
print(f"mean {m:.2f}, 95% CI [{lo:.2f}, {hi:.2f}], best {runs.max()}, sd {runs.std(ddof=1):.2f}")
for k in (2, 5, 20):
    print(f"best of {k} seeds beats a typical seed by about {best_of_k_inflation(k):.2f} points")
```

```text
mean 91.60, 95% CI [90.90, 92.30], best 92.4, sd 0.56
best of 2 seeds beats a typical seed by about 0.29 points
best of 5 seeds beats a typical seed by about 0.58 points
best of 20 seeds beats a typical seed by about 0.94 points
```

The last three lines come from a simulation in which every seed is drawn from the same normal distribution with standard deviation 0.5 points, so the "gain" is pure selection. If a baseline is reported as an average and the new method as its best of several seeds, a 0.6-point advantage can arise from five seeds alone. When you read "we report the best of N runs", the effective gain is smaller than the table shows.

## Use it

statsmodels and SciPy have the same tools. On the 2,000-example case the library results should match ours.

```python
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

table = [[1764, 60], [72, 104]]          # rows: A right/wrong, columns: B right/wrong
print("statsmodels McNemar exact p:", round(mcnemar(table, exact=True).pvalue, 4))
lo, hi = proportion_confint(1836, 2000, alpha=0.05, method="wilson")
print(f"statsmodels Wilson CI for B: [{100 * lo:.1f}, {100 * hi:.1f}]")
```

```text
statsmodels McNemar exact p: 0.3384
statsmodels Wilson CI for B: [90.5, 92.9]
```

Both agree with Step 2 and Step 3. `scipy.stats.bootstrap` provides a general bootstrap; its interval differs slightly from ours because the random resamples differ, but the conclusion for this example is the same.

## Common mistakes

- **Reading front to back and stopping at the method section.** The claim is in the abstract and the evidence is in the tables. Start with those and read the method only for the papers that survive.
- **Treating the bold number as a winner.** Bold marks the highest value, not a significant one. Ask for the interval, the number of seeds, or the test-set size.
- **Comparing unpaired intervals for a paired experiment.** Two models scored on the same examples should be compared on the examples where they differ, as McNemar's test and the paired bootstrap do.
- **Equating "published" with "true", or "arXiv" with "unreliable".** Check what was actually tested, not the venue's name.
- **Skipping the appendix and the limitations.** Training details, tuning budgets and failure cases are often there.
- **Not noting the version and date.** A claim about the best model or benchmark result ages quickly; write down which version of the paper and which leaderboard state you saw.

## Summary

- Read in passes (Keshav 2007): 5 to 10 minutes for the bird's-eye view and the five Cs, up to an hour for content without details, hours to re-create. Stop early when you can.
- An ML paper is a claim plus evidence: find the contributions list, then the main table and the ablation.
- A reported improvement needs an interval or a test: Wilson interval for a proportion, McNemar's exact test and a paired bootstrap for two classifiers on the same test set.
- Seeds, tuning budgets and the choice of reporting the best run add variation beyond test-set noise.
- arXiv posts preprints without refereeing; peer review is a filter by a few readers, not a replication.
- The same 0.6-point gain can be noise on 2,000 test examples and evidence on 10,000.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Kaplan, J. et al. (2020). Scaling laws for neural language models. arXiv:2001.08361.
- OpenAI (2023). GPT-4 technical report. arXiv:2303.08774.
- Keshav, S. (2007). How to read a paper. ACM SIGCOMM Computer Communication Review 37(3), 83-84.
- Efron, B. (1979). Bootstrap methods: another look at the jackknife. Annals of Statistics 7(1), 1-26.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association 22(158), 209-212.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika 12(2), 153-157.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation 10(7), 1895-1923.
- Henderson, P. et al. (2018). Deep reinforcement learning that matters. AAAI 2018. arXiv:1709.06560.
- Lipton, Z. C., Steinhardt, J. (2018). Troubling trends in machine learning scholarship. arXiv:1807.03341.
- Dodge, J. et al. (2019). Show your work: improved reporting of experimental results. EMNLP 2019. arXiv:1909.03004.
- Bruce, P., Bruce, A., Gedeck, P. (2020). Practical Statistics for Data Scientists, 2nd ed., O'Reilly. Chapters on sampling distributions, the bootstrap and significance testing.
