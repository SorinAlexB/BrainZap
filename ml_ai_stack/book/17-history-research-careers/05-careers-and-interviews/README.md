# 17.5 Careers, portfolios, and interviews

> Track: **Deep** · Time: ~90 min · Prerequisites: [1.1 Complexity and Big-O](../../01-cs-foundations/01-complexity-and-big-o/README.md), [6.21 Capstone: an end-to-end tabular ML project](../../06-classical-ml/21-capstone-tabular-project/README.md), [15.14 ML system design](../../15-system-design/14-ml-system-design/README.md)
>
> You will be able to: map the main ML-related roles to the parts of this book, plan what to study for a target role, build a portfolio that shows evidence instead of tool names, and solve and explain five classic interview problems (top-k, reservoir sampling, A/B-test sizing, expected waiting times, SQL window functions) with tested code.

**A note on claims.** Hiring practices, titles and the job market change from year to year and from country to country. This chapter says nothing about salaries, demand or how hard it is to get hired, because those cannot be checked from here and go out of date. What it does offer is a map of skills to this book, a checklist for portfolio projects, and practice problems whose solutions are tested. Where it describes how interviews usually go, treat that as common but not universal, and check each company's own description of its process.

**Origin.** There is no single source for this chapter. The practice problems use classic results: Vitter (1985) for reservoir sampling, Efraimidis and Spirakis (2006) for weighted sampling, the standard two-proportion sample-size formula (see Fleiss, Levin and Paik, 2003) and the martingale method of Li (1980) for waiting times for patterns ([references](#references)).

## Why this matters

A hiring decision is a prediction made from a few hours of evidence. You control some of the evidence: what you built, how you explain it, and whether you can solve and reason about problems live. People who learn ML from courses often know the methods but have no artefact that shows it, or have artefacts that show only that they followed a tutorial. This chapter turns the book you have just worked through into evidence, and gives you practice at the kinds of problems used to probe fundamentals.

## Intuition

Three ideas organise the chapter.

1. **Roles are bundles of skills, and the bundles overlap.** A "data scientist" in one company writes SQL all day; in another they train models; in a third they run experiments. Read the job description, list its verbs, and match them to skills.
2. **Evidence beats keywords.** "Used PyTorch" says little. "Reproduced a paper's claim on a CPU, found that the gain disappeared under a fair baseline, and wrote up why" says a lot, and invites a good conversation.
3. **Interviews sample skills; they do not measure all of them.** They test whether you can think aloud on a problem, state assumptions, test your own code, and reason about trade-offs. The skill is practised the same way every other skill is: with problems, feedback and repetition.

```mermaid
flowchart LR
    A["pick a target role<br/>(read 5 real job descriptions)"] --> B["map required skills<br/>to book parts, find gaps"]
    B --> C["study and build<br/>2 or 3 strong projects"]
    C --> D["write them up as evidence<br/>(result, baseline, limits)"]
    D --> E["practise interview problems<br/>aloud and timed"]
    E --> F["apply, get feedback,<br/>adjust the plan"]
    F --> B
```

## The idea, precisely

### A map from roles to this book

The following is this book's own simplification of common job families, not an official taxonomy. Each role lists the parts it leans on most (its **core**) and chapters worth knowing especially well. The data lives in [`src/careers_map.py`](src/careers_map.py) and is checked against the roadmap so that every chapter it names exists.

| Role | The work, in one line | Evidence a portfolio should show |
| --- | --- | --- |
| Data analyst | answer business questions with queries, summaries, charts and simple models | a well-argued analysis, clean data handling, correct statistics |
| Data scientist | frame a problem, model tabular data, communicate results and uncertainty | an end-to-end project with baseline, justified metric, error analysis |
| Machine learning engineer | turn models into reliable software: pipelines, serving, monitoring | a deployed model with tests, pipeline, monitoring and rollback plan |
| Research scientist or engineer | extend methods and test them with careful experiments | reproductions and small original experiments with variance and ablations |
| LLM application engineer | build products around language models: retrieval, tools, evals, cost | an LLM app with an evaluation suite and failure analysis |
| ML platform or MLOps engineer | build the systems others train and serve models on | infrastructure code with documented design, tests, measured performance |

Research roles often expect substantial research experience, such as a doctorate or a record of publications, though practices vary; reproduction and careful small experiments are the closest thing to that experience a self-taught reader can show.

### What a strong project contains

A good portfolio project answers a question and shows how you know the answer is right. The checklist in the code has eleven items; the ones people most often miss are a **baseline** (without one, no number means anything), **variance** (one run is an anecdote), **error analysis** (the average hides the failures), a **reproducible command** and **honest limitations**.

### Interview formats

Many hiring processes combine some of: a recruiter conversation; one or two coding rounds; an ML fundamentals round (bias and variance, evaluation, regularisation, leakage); an ML system design round; a deep dive into a project you did; a behavioural round; sometimes a take-home task or a research talk. Which ones appear depends on the role and company.

**For coding problems**, a reliable routine is: restate the problem and ask about edge cases; work an example by hand; state a brute-force solution and its cost; improve it, explaining why; write the code; test it on your example and on an edge case; state the time and space complexity ([1.1](../../01-cs-foundations/01-complexity-and-big-o/README.md)). The next section follows this routine.

**For ML design problems**, a template: clarify the goal and who uses the output; define the metric and its trade-offs; describe data and labels, including how labels arrive; start from a baseline; choose a model; describe training, serving and latency; plan evaluation (splits, online tests); plan monitoring and feedback loops; name failure modes ([15.14](../../15-system-design/14-ml-system-design/README.md)).

## Build it

### Step 1: map a role to a study plan

```python
from careers_map import ROLES, load_chapters, study_plan, validate_roles

chapters = load_chapters()                  # reads tools/roadmap.yaml
print("problems in the role map:", validate_roles(chapters))
for r in ROLES.values():
    print(f"{r.name:30s} core parts: {[p[:2] for p in r.core]}")

done = {"01-cs-foundations", "02-math-foundations", "03-probability-and-statistics"}
print("\nplan for a machine learning engineer who finished parts 1 to 3:")
for item in study_plan("machine learning engineer", done, chapters):
    print("  ", item)
```

```text
problems in the role map: []
data analyst                   core parts: ['01', '03', '05']
data scientist                 core parts: ['03', '05', '06']
machine learning engineer      core parts: ['01', '06', '08', '14']
research scientist or engineer core parts: ['02', '03', '07', '08', '09']
LLM application engineer       core parts: ['12', '13', '14']
ML platform or MLOps engineer  core parts: ['01', '14', '15']

plan for a machine learning engineer who finished parts 1 to 3:
   06-classical-ml
   08-deep-learning-core
   14-ml-production
   01-cs-foundations/10-software-engineering-for-ml
```

The plan lists the core parts you have not finished, in book order, then the key chapters of the parts you have, as a review list. It is a starting point to adjust against real job descriptions.

### Step 2: audit a portfolio project

```python
from careers_map import PORTFOLIO_ITEMS, PortfolioProject, portfolio_gaps

churn = PortfolioProject("customer churn model",
                         {"problem_statement", "data_provenance", "baseline", "metric_justified", "tests"})
for key in portfolio_gaps(churn):
    print(f"missing: {key:18s} {PORTFOLIO_ITEMS[key]}")
```

```text
missing: validation_sound   validation avoids leakage (time or group splits where needed)
missing: variance_reported  results come with seeds or intervals, not one number
missing: error_analysis     failures are examined and shown, not only the average score
missing: reproducible       one command or notebook reproduces the numbers; seeds and versions are fixed
missing: limitations        limitations and what you would do next are stated honestly
missing: no_secrets         no credentials, no private data in the repository or history
```

Each missing item is a concrete edit to the project. Six of eleven checks missing is a typical state for a first project, and most can be fixed in an afternoon: add a seed loop and an interval, write three paragraphs of error analysis, add a one-line command, state the limits.

What a **good README** does: it opens with the question and the headline result with its uncertainty ("recall of 0.71 ± 0.02 at 5% false positive rate, against 0.58 for the rule-based baseline"); says in two sentences what data was used and where it came from; shows one table, one error-analysis figure and three real failures; says how to rerun it; ends with limitations. What a **weak README** does: lists tools, shows a single accuracy, and has no way to rerun.

### Step 3: top-k frequent items (heaps)

*Problem.* Return the k most frequent elements of a list. *Brute force.* Count, sort all distinct items by count: O(u log u) for u distinct items. *Better.* Count in O(n), then select the top k with a heap of size k: O(u log k). When k is small relative to u, the heap wins; for k close to u it does not, and sorting is fine. State the tie-breaking rule out loud: we break ties by first appearance.

```python
from collections import Counter
from interview_problems import top_k_frequent

words = "the cat and the dog and the bird saw a cat".split()
print(top_k_frequent(words, 3))
print(Counter(words).most_common(3))
```

```text
['the', 'cat', 'and']
[('the', 3), ('cat', 2), ('and', 2)]
```

`Counter.most_common` agrees here; internally it uses the same idea. In an interview, say why you would not just sort, and what you would do if the stream did not fit in memory (approximate counting, covered by sketches such as count-min, beyond this chapter).

### Step 4: reservoir sampling

*Problem.* Sample k items uniformly from a stream of unknown length, in one pass, with memory O(k). *Idea (Algorithm R, described by Vitter, 1985, who credits it to Waterman).* Keep the first k items. For the i-th item (counting from 0, i ≥ k) draw j uniformly from 0..i; if j < k, put the item in slot j. *Why it is uniform.* By induction, after i + 1 items every item has probability k / (i + 1) of being in the reservoir: the new item enters with that probability, and an old item survives with probability (k / i) · (1 − 1 / (i + 1)) = k / (i + 1). Check it empirically: every one of 10 items should appear in a sample of 3 with probability 0.3.

```python
import numpy as np
from interview_problems import reservoir_sample

rng = np.random.default_rng(0)
trials = 20000
counts = Counter()
for _ in range(trials):
    counts.update(reservoir_sample(range(10), 3, rng))
print("inclusion frequency of each of 10 items (target 0.300):")
print([round(counts[i] / trials, 3) for i in range(10)])
```

```text
inclusion frequency of each of 10 items (target 0.300):
[0.301, 0.298, 0.297, 0.302, 0.304, 0.297, 0.302, 0.302, 0.299, 0.299]
```

The frequencies sit within about 0.005 of 0.3, which is one to two standard errors: the standard error of a frequency near 0.3 over 20,000 trials is about 0.003. The tests check uniformity for the correct version.

A common wrong answer draws j from 0..k instead of 0..i. Every new item then enters with the fixed probability k/(k+1), which does not shrink as the stream grows, so late items are over-represented and early items are pushed out. The same simulation with that mistake shows it:

```python
def wrong_reservoir_sample(stream, k, rng):
    """Wrong on purpose: j is drawn from 0..k instead of 0..i."""
    reservoir = []
    for i, x in enumerate(stream):
        if i < k:
            reservoir.append(x)
        else:
            j = int(rng.integers(0, k + 1))
            if j < k:
                reservoir[j] = x
    return reservoir

rng = np.random.default_rng(0)
counts = Counter()
for _ in range(trials):
    counts.update(wrong_reservoir_sample(range(10), 3, rng))
print("wrong version (j from 0..k), inclusion frequency of each of 10 items:")
print([round(counts[i] / trials, 3) for i in range(10)])
```

```text
wrong version (j from 0..k), inclusion frequency of each of 10 items:
[0.132, 0.131, 0.133, 0.131, 0.181, 0.236, 0.316, 0.423, 0.567, 0.749]
```

The last item is in the sample three times in four, the first only about one time in eight, instead of 0.3 each.

### Step 5: how many users does an A/B test need?

*Problem.* The baseline conversion rate is 10%. How many users per group do you need to detect an absolute lift to 12%, with a two-sided test at 5% significance and 80% power? With p₁ = 0.10, p₂ = 0.12, p̄ = (p₁ + p₂) / 2:

```text
n  =  ( z(1−α/2) · sqrt(2 p̄ (1 − p̄))  +  z(power) · sqrt(p₁(1−p₁) + p₂(1−p₂)) )²  /  (p₂ − p₁)²
```

where z(q) is the standard normal quantile. The first term uses the variance under the null hypothesis (equal rates), the second under the alternative. Verify by simulation that this n gives about 80% power:

```python
import math
from interview_problems import ab_sample_size

print("per group, 10% -> 12%:", ab_sample_size(0.10, 0.02))
print("per group, 10% -> 11%:", ab_sample_size(0.10, 0.01))
print("per group,  5% ->  6%:", ab_sample_size(0.05, 0.01))

rng = np.random.default_rng(1)
p1, p2, n, trials, rejects = 0.10, 0.12, ab_sample_size(0.10, 0.02), 2000, 0
for _ in range(trials):
    x1, x2 = rng.binomial(n, p1), rng.binomial(n, p2)
    pooled = (x1 + x2) / (2 * n)
    z = (x2 / n - x1 / n) / math.sqrt(2 * pooled * (1 - pooled) / n)
    rejects += abs(z) > 1.96
print("simulated power:", rejects / trials)
```

```text
per group, 10% -> 12%: 3841
per group, 10% -> 11%: 14751
per group,  5% ->  6%: 8158
simulated power: 0.7945
```

Halving the detectable lift roughly quadruples n, because n scales with 1 / (p₂ − p₁)². Interviewers often follow up on pitfalls: stopping the test early when the result looks good inflates false positives; looking at many metrics needs a multiplicity correction; users in both groups can interact (network effects); and a statistically significant lift can be too small to matter. [5.6](../../05-data-science/06-experiments-and-ab-testing/README.md) covers these.

### Step 6: expected tosses to a pattern

*Problem.* On average, how many fair-coin tosses until HH first appears? Until HT? Many people say 4 for both. *Method.* Track the length s of the longest suffix of the tosses so far that is a prefix of the pattern; E[s] = 1 + (E[next(s, H)] + E[next(s, T)]) / 2, with E[L] = 0 for a pattern of length L. This is a small linear system.

```python
from interview_problems import expected_tosses

for pattern in ("H", "HT", "HH", "HTH", "HHH"):
    print(f"{pattern:4s} {expected_tosses(pattern):5.1f}")

rng = np.random.default_rng(0)
for pattern in ("HH", "HT"):
    total = 0
    for _ in range(20000):
        seq = ""
        while not seq.endswith(pattern):
            seq += "HT"[rng.integers(0, 2)]
        total += len(seq)
    print(f"simulated {pattern}: {total / 20000:.2f}")
```

```text
H      2.0
HT     4.0
HH     6.0
HTH   10.0
HHH   14.0
simulated HH: 6.01
simulated HT: 3.99
```

HH takes 6 tosses on average and HT takes 4, though each pattern has probability 1/4 at any given position. The difference is how a failed attempt feels. After an H, a failure for HT means another H, and you are still holding an H, one toss from success. After an H, a failure for HH means a T, and all progress is lost. Put differently, HH overlaps itself, so its occurrences clump together and the first one takes longer on average. Li (1980) gives a closed form, which the linear system reproduces.

### Step 7: a SQL window function

*Problem.* Return the employees with the second-highest salary in each department. A tempting `ORDER BY salary DESC LIMIT 1 OFFSET 1` works for one department only. Use a window function: `DENSE_RANK()` partitioned by department. `DENSE_RANK` gives tied salaries the same rank and does not skip ranks, so rank 2 is the second distinct salary; `RANK` would skip rank 2 after a tie for first place, and `ROW_NUMBER` breaks ties arbitrarily. Say in the interview which meaning of "second highest" you assumed.

```python
import duckdb
from interview_problems import SECOND_HIGHEST_SQL

con = duckdb.connect()
con.execute("CREATE TABLE employees(name VARCHAR, department VARCHAR, salary INTEGER)")
con.execute("""INSERT INTO employees VALUES
  ('a','x',100), ('b','x',90), ('c','x',90), ('d','x',80),
  ('e','y',70), ('f','y',70), ('g','y',60), ('h','z',50)""")
for row in con.execute(SECOND_HIGHEST_SQL).fetchall():
    print(row)
```

```text
('x', 'b', 90)
('x', 'c', 90)
('y', 'g', 60)
```

In department x, b and c share the second-highest salary 90; in y the two employees at 70 tie for first place, so the second distinct salary is 60 (g); z has a single employee and no second rank. More SQL is in [1.8](../../01-cs-foundations/08-sql-and-databases/README.md).

### Step 8: ML fundamentals questions

Fundamentals rounds ask short conceptual questions. A good answer states the idea in one sentence, gives a concrete example, and names the trade-off. Practise answering these aloud; each points to where the book builds the answer:

| Question | Where to review |
| --- | --- |
| Explain bias and variance, and how you would diagnose each | [6.3](../../06-classical-ml/03-bias-variance-and-overfitting/README.md) |
| Why does L1 give sparse solutions and L2 does not? | [6.4](../../06-classical-ml/04-regularization/README.md) |
| Your model has 99% accuracy and the positive class is 1%. What do you check? | [6.6](../../06-classical-ml/06-evaluation-metrics/README.md) |
| How could data leakage have happened here, and how do you find it? | [6.7](../../06-classical-ml/07-cross-validation-and-tuning/README.md) |
| Why does a random forest generalise better than one tree? | [6.11](../../06-classical-ml/11-random-forests/README.md) |
| What goes wrong when a deep network does not train, and what do you try first? | [8.11](../../08-deep-learning-core/11-training-recipes-and-debugging/README.md) |
| Why do transformers scale attention by 1/sqrt(d)? | [9.4](../../09-architectures/04-attention/README.md) |
| How does a retrieval-augmented system fail, and how do you measure it? | [13.4](../../13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md) |
| What is training-serving skew and how do you prevent it? | [15.14](../../15-system-design/14-ml-system-design/README.md) |

### Step 9: running an ML project week by week

A portfolio project of a few hundred lines still needs a plan, and the common failure is not a hard problem but a project that sits for two months as a notebook and never gets deployed. Gift and Deza (2021) suggest a routine that works for a solo project as well as a team, and it is cheap to try. Plan a **10 to 12 week** project as weekly milestones, each ending in a **demo**: something you can run and show, however small. Cut the work into tasks of about **4 hours** or less, so that progress is visible every day and one task cannot hide a week of trouble. Keep a **three-column board** (to do, in progress, done) with each task as one card, and a limit on how many cards are in progress at once. The weekly demo matters most. A pipeline that has never run end to end tends to hide its integration problems (the model expects a column the API does not send; the data load only works on your laptop) until the end of the project; a demo every week forces a thin version of everything to exist early and then be thickened.

`plan_weeks` in [`src/project_plan.py`](src/project_plan.py) turns a task list with dependencies into that schedule. It splits any task longer than 4 hours into equal parts that must be done in order (an item in the table below is a task or a part of one), sorts tasks so that dependencies come first (a topological order), and packs them into weeks by **first fit**: each task goes into the earliest week that is not before the weeks of its dependencies and still has room. With 10 hours a week:

```python
from project_plan import Task, plan_weeks

tasks = [
    Task("define the question and metric", 3),
    Task("collect and clean the data", 10, ("define the question and metric",)),
    Task("explore the data", 6, ("collect and clean the data",)),
    Task("leak-free train/validation split", 4, ("collect and clean the data",)),
    Task("baseline model", 4, ("leak-free train/validation split",)),
    Task("feature engineering", 10, ("explore the data", "baseline model")),
    Task("tuned model", 8, ("feature engineering",)),
    Task("error analysis", 8, ("tuned model",)),
    Task("tests and one-command rerun", 8, ("tuned model",)),
    Task("prediction API", 10, ("tuned model",)),
    Task("monitoring and rollback plan", 6, ("prediction API",)),
    Task("README, results and limitations", 6, ("error analysis", "tests and one-command rerun", "monitoring and rollback plan")),
]
weeks = plan_weeks(tasks, hours_per_week=10)
print(f"{sum(t.hours for t in tasks):.0f} hours of work -> {len(weeks)} weeks")
for w in weeks:
    print(f"week {w.number:2d}  {w.hours:4.1f} h  {len(w.tasks)} items  demo after: {w.demo}")
```

```text
83 hours of work -> 10 weeks
week  1   9.7 h  3 items  demo after: collect and clean the data (2/3)
week  2   9.3 h  3 items  demo after: explore the data (2/2)
week  3   8.0 h  2 items  demo after: baseline model
week  4  10.0 h  3 items  demo after: feature engineering (3/3)
week  5   8.0 h  2 items  demo after: tuned model (2/2)
week  6   8.0 h  2 items  demo after: error analysis (2/2)
week  7   8.0 h  2 items  demo after: tests and one-command rerun (2/2)
week  8  10.0 h  3 items  demo after: prediction API (3/3)
week  9   9.0 h  3 items  demo after: README, results and limitations (1/2)
week 10   3.0 h  1 items  demo after: README, results and limitations (2/2)
```

Two things to notice. Long tasks became chains of parts (collect and clean the data runs over three sessions), which is what turns a vague "two weeks of cleaning" into a sequence of visible steps. And the plan reaches a working baseline in week 3 and a prediction API in week 8, well before the write-up, because the dependencies, not the wish list, set the order. First fit is a heuristic, not an optimal schedule: it can leave a few hours unused at the end of a week when the next task does not fit, and it ignores the real calendar. Treat the output as a first draft, then replan when a week slips; plans that are never revised are fiction.

## Use it

Our A/B sample size against `statsmodels`, which uses a slightly different effect-size approximation (an arcsine transform), and our top-k against the standard library:

```python
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

effect = proportion_effectsize(0.12, 0.10)
print("statsmodels:", round(NormalIndPower().solve_power(effect_size=effect, alpha=0.05, power=0.8)),
      " ours:", ab_sample_size(0.10, 0.02))
```

```text
statsmodels: 3835  ours: 3841
```

The two agree to within a few users out of nearly four thousand: different approximations of the same quantity. In real work, use the library and know what its formula is. For samples from a fixed list rather than a stream, `random.sample` and `numpy.random.Generator.choice(..., replace=False)` do what reservoir sampling does without the single-pass constraint.

## Common mistakes

- **A portfolio of tutorial clones.** Titanic, MNIST and stock-price prediction have been done thousands of times. A project becomes yours when you ask a new question or add a careful evaluation.
- **Listing tools instead of evidence.** Say what you found and how you know it, not which libraries you imported.
- **Reporting one number.** No baseline, no seed variance, no error analysis: the reader cannot tell whether you understood the problem.
- **Memorising solutions.** Interviewers change the problem slightly. If you cannot say why the solution works and what breaks it, you will stall at the first follow-up.
- **Coding in silence.** The interview evaluates how you think. State assumptions, ask about edge cases, test your own code before you are asked.
- **Overclaiming.** Do not list skills you cannot discuss in depth, or present work you cannot explain line by line. How you may use AI assistants in take-home tasks and live interviews differs between employers, so ask, and follow the rule you are given.
- **A project with no demo until the end.** Integration problems (a model that expects a column the API never sends) surface late and cost the most. Run a thin version end to end in the first weeks and demo something every week (Step 9).
- **Committing secrets or private data.** Check the repository, including its history, for keys and personal data before making it public.

## Summary

- Roles are overlapping bundles of skills; map each job description's verbs to book parts and study the gaps. The chapter's role map is a simplification, not a taxonomy.
- Two or three strong projects beat many weak ones. A strong project has a question, a baseline, variance, error analysis, a one-command rerun, tests and honest limits.
- Practise interview problems aloud: restate, give an example, brute force, improve, code, test, state complexity.
- Know the classics and why they work: a heap for top-k, Algorithm R for reservoir sampling (each item kept with probability k / n), the sample-size formula for A/B tests (n scales with 1 / lift²), self-overlap in waiting times for patterns, and `DENSE_RANK` for "second highest".
- For ML design questions, follow a template: goal, metric, data and labels, baseline, model, serving, evaluation, monitoring, failure modes.
- Run a project as 10 to 12 weekly milestones, each ending in a demo, with tasks of about 4 hours and a three-column board; schedule them from the dependencies (topological order, first fit), and replan when a week slips.
- Check hiring facts against current sources; they change faster than any book.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Gift, N., Deza, A. (2021). *Practical MLOps*. O'Reilly. Appendix H, "Technical Project Management" (weekly demos, small tasks, a three-column board) and Appendix E (a technical portfolio).
- Vitter, J. S. (1985). Random sampling with a reservoir. ACM Transactions on Mathematical Software 11(1), 37-57.
- Efraimidis, P. S., Spirakis, P. G. (2006). Weighted random sampling with a reservoir. Information Processing Letters 97(5), 181-185.
- Fleiss, J. L., Levin, B., Paik, M. C. (2003). Statistical Methods for Rates and Proportions, 3rd edition. Wiley.
- Li, S.-Y. R. (1980). A martingale approach to the study of occurrence of sequence patterns in repeated experiments. The Annals of Probability 8(6), 1171-1176.
