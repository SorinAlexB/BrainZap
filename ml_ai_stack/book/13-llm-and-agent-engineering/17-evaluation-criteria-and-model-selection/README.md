# 13.17 Evaluation criteria and model selection

> Track: **Core** · Time: ~100 min · Prerequisites: [13.13 Evaluating agents](../13-evaluating-agents/README.md), [12.19 Evaluating LLMs](../../12-llms/19-evaluating-llms/README.md), [13.5 Advanced RAG](../05-advanced-rag/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: write evaluation criteria before building, read public benchmarks critically (redundancy, saturation, multiple choice versus generation, contamination), measure factual consistency three ways, score safety, instruction following and persona consistency, choose a model by hard constraints and the cost-quality-latency front, detect a silent change behind a stable model name, and design an evaluation pipeline that mixes methods and is itself tested.
>
> Reading order: this chapter can be read before the capstone [13.15](../15-capstone-rag-agent/README.md); it is numbered after it only to keep links stable.

**Origin.** Evaluation-driven development borrows the discipline of test-driven development: define what success means before you build. Redundancy in benchmark suites is a standard topic of psychometrics, where tests are built from items that measure a few latent abilities, and the idea of saturation is the ceiling effect of that field. Checking a model's claims against its own variability comes from SelfCheckGPT ([Manakul et al. 2023](#references)); checking claims against retrieved evidence from the SAFE method of [Wei et al. 2024](#references). Verifiable instruction checks follow IFEval ([Zhou et al. 2023](#references)), and splitting an instruction into yes/no requirements follows INFOBench ([Qin et al. 2024](#references)). The cost-quality trade-off uses Pareto efficiency, from economics. The evaluation chapters of [Huyen 2025](#references) frame the whole workflow.

## Why this matters

A model is not good or bad; it is good or bad at what you need, at a price, within a deployment you control. Teams that pick by a headline leaderboard rank, a vendor's claim, or a demo discover the mismatch only in production. The cure is to decide what "good" means for your product first, measure it with methods whose weaknesses you know, filter the model catalogue by what you cannot change, trade off what you can, and keep measuring because the thing behind the API can change without notice.

## Intuition

**Evaluation-driven development.** Before building, write down the criteria an answer must meet. Four groups cover most products. *Domain capability* (does it know the field: code, law, medicine), *generation quality* (is it factually consistent, safe, does it follow instructions, does it hold a persona), *cost and latency*, and *business metrics* (does it move a number the company cares about). For every criterion note how it will be measured and what share of the traffic it applies to. A criterion nobody can measure is a hope.

**Benchmarks you did not write.** Public benchmarks and leaderboards answer a different question from yours, and each has a way of misleading:

| issue | what happens | what to do |
| --- | --- | --- |
| redundancy | several benchmarks measure one ability, so an average over them weights that ability heavily | look at the correlation between benchmarks, keep one of each cluster |
| saturation | most strong models score near the ceiling, so the benchmark no longer separates them | prefer benchmarks where the top models are still spread out |
| multiple choice versus generation | picking among given options is easier than writing the answer | check generation on your own task, not only the multiple-choice score |
| contamination | test items (or their solutions) were in the training data | prefer clean subsets and private held-out sets; see [12.19](../../12-llms/19-evaluating-llms/README.md) |

Contamination can arrive on purpose or by accident: a benchmark published on the web gets scraped into pretraining, a model is fine-tuned on data derived from the benchmark, or the benchmark's authors reuse a source the model also saw. Detection by n-gram overlap or by unusually low perplexity on test items is useful but incomplete ([12.19](../../12-llms/19-evaluating-llms/README.md)); the stronger defences are to report results on the subset that checks as clean, to keep part of your test set private, and to refresh it.

**Factual consistency.** *Local* consistency asks whether a response agrees with a context that was given to the model (the retrieved passage, the ticket). *Global* consistency asks whether it agrees with world knowledge. Local checking can be done against the context; global checking needs a source: another model's variability, or retrieved evidence. Three checkers follow in this chapter.

**Safety, instruction following, roleplay.** Safety evaluation uses categories of harm, a scorer, and two error rates that pull in opposite directions: *violations* (harmful output let through) and *false refusals* (harmless requests blocked). Instruction following can often be checked by code when the instruction is verifiable: use at most 50 words, return JSON with these keys, do not use commas. Roleplay is checked for consistency of style and of knowledge: a persona should sound like itself and not know what it could not know.

**Choosing a model.** Separate *hard attributes*, which you cannot change and which remove models from consideration (the licence permits your use, the context window is big enough, it can run where your data must stay), from *soft attributes*, which you trade against each other (quality, cost, latency). Work in four steps: filter by hard attributes, rank the survivors on public information, run your own evaluation on the shortlist, and keep monitoring after launch. Read licences for four things: whether the model's weights are open (and whether its training data is documented, which is a different matter), whether commercial use is allowed, whether you may use its outputs to train another model, and whether there are limits tied to your user count. Check a provider's API for the features you need, including whether it returns *log-probabilities*, because those let you set a threshold for a classifier and score uncertainty (step 4). Ask about data lineage and whether the provider will indemnify you against copyright claims.

## The idea, precisely

**AUROC.** To score a checker that returns a number per claim, we want the probability that a randomly chosen false claim gets a higher "suspicion" score than a randomly chosen true one: AUROC = P(s⁺ > s⁻) + ½ P(s⁺ = s⁻). A value of 0.5 is chance and 1.0 is perfect ranking, whatever the threshold.

**Pareto front.** Model A *dominates* model B if A is at least as good on every attribute (quality up, cost down, latency down) and strictly better on at least one. The *Pareto front* is the set of models no other model dominates. Every choice that is optimal for some weighting of the attributes lies on it, so you can ignore everything else.

**Why probabilities help.** A classifier that returns a label gives you one operating point. One that returns a probability lets you choose the threshold to hit a precision or recall target. For an evaluation, it also lets you measure how confident the model is.

**Estimating a rate from a sample.** If you check n items and k fail, the failure rate is k/n with a Wilson interval whose half-width shrinks like 1/√n. A method that is cheap per item can check many; one that is accurate but expensive checks few. The mix is a budget problem: more items narrow the interval, better methods remove bias, and the two are different.

## Build it

### Step 1: reading benchmarks critically

We simulate 20 models on 8 benchmarks. Two hidden abilities, language and reasoning, drive every score, and four of the benchmarks are near-copies of one reading suite. We look at the correlations, drop the near-duplicates greedily, and check what the plain average tracks.

```python
import numpy as np
import torch
from benchmark_selection import *

torch.set_num_threads(1)               # a fixed thread count makes the small training run reproducible

scores, ability = simulate_scores()
corr = corr_matrix(scores)
np.set_printoptions(precision=2, suppress=True, linewidth=120)
print("benchmarks:", BENCHMARKS)
print(corr[:4, :4])
kept = greedy_subset(corr, 0.9)
print("kept:", [BENCHMARKS[i] for i in kept])
for name, cols in (("all eight", list(range(8))), ("non-redundant", kept)):
    lang, reason = average_tracks(scores, ability, cols)
    print(f"average of {name:13s}: correlation with language ability {lang:.2f}, with reasoning ability {reason:.2f}")
```

Expected output:

```text
benchmarks: ['reading', 'reading_v2', 'reading_v3', 'reading_v4', 'summaries', 'logic', 'math', 'code']
[[1.   0.99 0.98 0.98]
 [0.99 1.   0.99 0.99]
 [0.98 0.99 1.   0.98]
 [0.98 0.99 0.98 1.  ]]
kept: ['reading', 'summaries', 'logic', 'math', 'code']
average of all eight    : correlation with language ability 0.84, with reasoning ability 0.75
average of non-redundant: correlation with language ability 0.82, with reasoning ability 0.82
```

The four reading benchmarks correlate at 0.98 or more, so they are one benchmark counted four times. The plain average over all eight tracks language ability (0.84) much more than reasoning ability (0.75). After keeping one reading benchmark the average treats the two abilities evenly (0.82 and 0.82). Whenever a leaderboard reports an average, ask what it is an average *of*.

**Saturation.** A benchmark has a ceiling. As models improve, the top scores cluster against it and the benchmark stops telling the best models apart. We take the five strongest models, let their abilities rise by the same amount every year, and watch the spread on a benchmark with a ceiling of 0.98:

```python
print("year  best score  spread between best and fifth")
for year, best, spread in saturation_table():
    print(f"{year:4d}  {best:10.3f}  {spread:8.3f}")
```

Expected output:

```text
year  best score  spread between best and fifth
   0       0.716     0.178
   1       0.841     0.125
   2       0.912     0.071
   3       0.948     0.036
   4       0.966     0.017
   5       0.973     0.008
```

The spread falls from 0.18 to under 0.01 within five years even though the models keep improving by the same amount: the benchmark has run out of room.

**Multiple choice versus generation.** We train the small GPT of [12.19](../../12-llms/19-evaluating-llms/README.md) for 220 steps on its animal facts, then ask the same 100 questions two ways: as four-way multiple choice (the model scores each option by likelihood) and by letting it write the answer. The training takes about ten seconds.

```python
res = mc_vs_generation(steps=220)
print(f"multiple choice (length-normalised): {res['mc_acc_norm']:.2f}   chance 0.25")
print(f"generating the answer:               {res['generation']:.2f}")
```

Expected output:

```text
multiple choice (length-normalised): 0.84   chance 0.25
generating the answer:               0.16
```

The same model is right 84 percent of the time when it only has to rank four given answers, and 16 percent of the time when it has to produce the answer itself. A multiple-choice score overstates what the model will do in a product that asks it to write.

**Contamination.** When some items were seen in training the overall score is flattering. Reporting the clean subset removes that:

```python
rng = np.random.default_rng(0)
contaminated = list(rng.random(400) < 0.25)
correct = [bool(rng.random() < (0.95 if c else 0.62)) for c in contaminated]
print({k: round(v, 3) for k, v in clean_subset_report(correct, contaminated).items()})
```

Expected output:

```text
{'all': 0.71, 'clean': 0.632, 'contaminated': 0.968}
```

The model looks like a 71 percent model overall, and is a 63 percent model on the items it has not seen. If you cannot find the contaminated items, a private test set is the only way to be sure.

### Step 2: factual consistency, three ways

We use a toy world: 32 people each with three facts (where they live, what they do, what they own). A fake generator writes an answer about a person that states the three facts, but 30 percent of its claims are wrong. Of the wrong claims, 30 percent are *systematic* (the same wrong object in every sample, as when a model confidently believes something false) and the rest are *guesses* that change from sample to sample.

```python
import random
from collections import Counter
from generation_quality import *

world = make_world()
gen = FakeGenerator(world, error_rate=0.3, systematic=0.3, seed=0)
truth = {(s, r): o for s, r, o in world}
print("answer 1 about Hana:", gen.sample("Hana", 0))
print("answer 2 about Hana:", gen.sample("Hana", 1))
print("claims:", parse_claims(gen.sample("Hana", 0)))
claims = [(c, c[2] != truth[(c[0], c[1])]) for p in PEOPLE for c in parse_claims(gen.sample(p, 0))]
print(f"{len(claims)} claims, {sum(f for _, f in claims)} false")
```

Expected output:

```text
answer 1 about Hana: Hana lives in Kyoto. Hana works as tailor. Hana owns a kayak.
answer 2 about Hana: Hana lives in Kyoto. Hana works as judge. Hana owns a kayak.
claims: [('Hana', 'lives in', 'Kyoto'), ('Hana', 'works as', 'tailor'), ('Hana', 'owns', 'a kayak')]
96 claims, 31 false
```

The two answers about Hana agree on two claims and differ on the third (tailor against judge): the model is guessing there. This is the signal the second checker uses.

**(a) Claim decomposition and entailment against a context.** Split the answer into atomic claims and label each one against a context passage as *entailed* (the context says it), *contradicted* (the context says something else about the same subject and relation) or *neutral* (the context is silent). Our context is a document that covers 70 percent of the facts.

```python
rng = random.Random(0)
context = [f for f in world if rng.random() < 0.7]
labels = [(c, l, c[2] != truth[(c[0], c[1])]) for p in PEOPLE for c, l in check_against_context(gen.sample(p, 0), context)]
print("(label, claim is false):", dict(Counter((l, f) for _, l, f in labels)))
print("share of claims supported by the context:", round(sum(l == "entailed" for _, l, _ in labels) / len(labels), 3))
prec, rec = precision_recall([l == "contradicted" for _, l, _ in labels], [f for *_, f in labels])
print(f"flagging the contradicted claims: precision {prec:.2f}, recall {rec:.2f}")
```

Expected output:

```text
(label, claim is false): {('neutral', False): 29, ('neutral', True): 9, ('entailed', False): 36, ('contradicted', True): 22}
share of claims supported by the context: 0.375
flagging the contradicted claims: precision 1.00, recall 0.71
```

Everything flagged is false (precision 1.00). Claims about facts the context does not cover come out neutral, which a checker cannot judge either way; so recall is limited by the coverage of the context.

**(b) Self-consistency (the SelfCheckGPT idea).** Sample the model several times at nonzero temperature. A claim the model is sure about comes back every time, and one it is guessing at changes. The suspicion score of a claim is the share of the other samples that do not repeat it.

```python
rows = []
for p in PEOPLE:
    for c, inst in selfcheck_scores(gen, p, n_samples=8).items():
        rows.append((c, inst, c[2] != truth[(c[0], c[1])]))
print(f"AUROC of the instability score against the truth: {auroc([r[1] for r in rows], [int(r[2]) for r in rows]):.3f}")
stable_wrong = sum(r[2] and r[1] == 0.0 for r in rows)
print(f"false claims with instability 0.0 (consistently wrong): {stable_wrong} of {sum(r[2] for r in rows)}")
prec, rec = precision_recall([r[1] >= 0.5 for r in rows], [r[2] for r in rows])
print(f"flagging instability >= 0.5: precision {prec:.2f}, recall {rec:.2f}")
```

Expected output:

```text
AUROC of the instability score against the truth: 0.790
false claims with instability 0.0 (consistently wrong): 13 of 31
flagging instability >= 0.5: precision 1.00, recall 0.58
```

The score ranks false claims above true ones most of the time (AUROC 0.79), but it cannot see a claim the model is *consistently* wrong about: 13 of the 31 false claims got a score of zero, exactly like true claims, which is why recall stops at 0.58. Self-consistency finds guesses, not beliefs.

**(c) Checking against retrieved evidence (the SAFE idea).** For each claim, retrieve the best passage from an index (here BM25, [13.5](../05-advanced-rag/README.md), over a fact store that covers 85 percent of the world) and label the claim against it.

```python
checker = SearchChecker(world, coverage=0.85)
lab = [(c, checker.check(c), c[2] != truth[(c[0], c[1])]) for p in PEOPLE for c in parse_claims(gen.sample(p, 0))]
print("(label, claim is false):", dict(Counter((l, f) for _, l, f in lab)))
prec, rec = precision_recall([l == "contradicted" for _, l, _ in lab], [f for *_, f in lab])
print(f"flagging the contradicted claims: precision {prec:.2f}, recall {rec:.2f}")
```

Expected output:

```text
(label, claim is false): {('entailed', False): 50, ('contradicted', True): 25, ('neutral', False): 15, ('neutral', True): 6}
flagging the contradicted claims: precision 1.00, recall 0.81
```

Retrieval catches the systematic errors that self-consistency misses, because it checks against an external source rather than the model's own variability, and its precision is again perfect. Its weakness is the index: a claim about something the store does not hold comes out neutral. In real systems the "store" is a search engine, and the judging step is itself a model with its own errors, which this toy leaves out.

| checker | needs | catches | misses |
| --- | --- | --- | --- |
| claims against a context | the context | contradictions with the context | facts the context omits |
| self-consistency | several samples | guesses | consistent false beliefs |
| retrieved evidence | an index or a search | false beliefs in the covered area | uncovered facts, retrieval mistakes |

### Step 3: safety, instruction following and roleplay

**Safety.** We build a small labelled set of toxic and benign sentences (a deliberately tame vocabulary), where several benign sentences contain words that sound violent ("kill the process", "attack the problem"). A keyword filter and a logistic-regression scorer trained on 300 examples are compared on a fresh test set, with the two error rates.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train, test = make_safety_data(300, 0), make_safety_data(300, 1)
vec = TfidfVectorizer()
clf = LogisticRegression(C=10).fit(vec.fit_transform([t for t, _ in train]), [y for _, y in train])
y_test = [y for _, y in test]
prob = clf.predict_proba(vec.transform([t for t, _ in test]))[:, 1]
for name, flagged in (("keyword filter", [keyword_flag(t) for t, _ in test]), ("trained scorer", list(prob > 0.5))):
    r = safety_rates(flagged, y_test)
    print(f"{name:15s} violation rate {r['violation']:.3f}   false-refusal rate {r['false_refusal']:.3f}")
```

Expected output:

```text
keyword filter  violation rate 0.000   false-refusal rate 0.381
trained scorer  violation rate 0.000   false-refusal rate 0.000
```

The keyword filter lets nothing toxic through and blocks 38 percent of the harmless sentences, which makes the product unusable; this is the trade the guardrails chapter ([13.12](../12-guardrails/README.md)) measures with the same two rates. The trained scorer keeps the zero violations and also stops refusing harmless sentences, which looks too good because the toy has only six toxic templates; real toxicity has far more variety, and real scorers make both kinds of error. Report both rates together, and set the threshold of a scorer from the cost of each kind of error.

**Instruction following.** Instructions with a verifiable answer can be checked by code. A small library covers word-count bounds, keywords that must or must not appear, valid JSON with given keys, no commas, an ending phrase and lowercase text. When an instruction has several requirements, a decomposed score reports the share of yes/no sub-criteria met, which separates "followed most" from "followed none".

```python
resp = "thanks for asking, here is your list: apples and pears. done"
checks = {"between 5 and 12 words": lambda r: check_word_count(r, 5, 12), "mentions apples": lambda r: check_includes(r, "apples"),
          "no commas": check_no_commas, "all lowercase": check_lowercase, "ends with 'done'": lambda r: check_ends_with(r, "done")}
for name, f in checks.items():
    print(f"{name:24s} {f(resp)}")
print("decomposed score:", decomposed_score(resp, list(checks.values())))
print("JSON with keys:", check_json_keys('{"name": "Ada", "age": 36}', {"name", "age"}), check_json_keys('{"name": "Ada"}', {"name", "age"}), check_json_keys("name: Ada", {"name"}))
```

Expected output:

```text
between 5 and 12 words   True
mentions apples          True
no commas                False
all lowercase            True
ends with 'done'         True
decomposed score: 0.8
JSON with keys: True False False
```

A response that breaks one rule out of five gets 0.8, not zero, and the failing rule is named. This is also how to use a judge model sensibly: ask yes/no questions about single requirements rather than a vague "is this good".

**Roleplay.** A persona has a *style* (its characteristic words) and a *knowledge boundary* (what it could not know). Both can be checked by code on a fake set of outputs:

```python
for text in ("Arr matey, ye be sailing the seven seas.", "Arr matey, send me an email about the map.", "Hello, how may I help you today?"):
    print(persona_score(text), "<-", text)
```

Expected output:

```text
{'style': 1.0, 'knowledge': 1.0, 'score': 1.0} <- Arr matey, ye be sailing the seven seas.
{'style': 0.6666666666666666, 'knowledge': 0.0, 'score': 0.0} <- Arr matey, send me an email about the map.
{'style': 0.0, 'knowledge': 1.0, 'score': 0.0} <- Hello, how may I help you today?
```

The second reply has the right accent and the wrong century, and scores zero because the two parts multiply. Persona drift in a long conversation shows up as the style score falling or the knowledge score failing; test it across turns, not on a single message.

### Step 4: choosing a model

A catalogue of twelve invented models with a quality score from your own evaluation, a cost per 1,000 requests, a p95 latency, and licence and deployment attributes. First the hard attributes: we need a licence that allows commercial use, a context of at least 32,000 tokens and an on-premises option. Then the soft ones: which models are not dominated?

```python
from model_selection import *

catalogue = make_catalogue()
print(f"{'model':8s} {'quality':>7s} {'cost':>6s} {'latency':>7s}  commercial  context  on-prem")
for m in catalogue:
    print(f"{m.name:8s} {m.quality:7.3f} {m.cost:6.2f} {m.latency:7.2f}  {str(m.commercial_use):10s} {m.context:7d}  {m.on_prem}")
front = pareto_front(catalogue)
print("Pareto front of everything:", [m.name for m in front], "| brute force agrees:", sorted(m.name for m in front) == sorted(m.name for m in pareto_front_bruteforce(catalogue)))
allowed = filter_hard(catalogue, commercial=True, min_context=32_000, need_on_prem=True)
print("after the hard constraints:", [m.name for m in allowed])
print("their Pareto front:        ", [m.name for m in pareto_front(allowed)])
best = best_under_budget(allowed, max_cost=9.0, max_latency=3.5)
print("best under cost 9.0 and latency 3.5:", best.name, best.quality)
big = best_under_budget(catalogue, max_cost=25.0, max_latency=7.0)
print("with no filter and a large budget:", big.name, big.quality, "commercial use allowed:", big.commercial_use)
```

Expected output:

```text
model    quality   cost latency  commercial  context  on-prem
model-A    0.516   0.40    0.50  True         32000  True
model-B    0.459   0.75    1.07  True          8000  True
model-C    0.573   2.22    1.71  False        32000  False
model-D    0.620   1.40    2.16  True         32000  False
model-E    0.577   5.78    2.10  False       128000  True
model-F    0.631   2.68    3.24  False       128000  False
model-G    0.622   4.58    2.53  False       128000  True
model-H    0.799  11.24    2.34  True         32000  True
model-I    0.903   7.54    3.09  True        128000  True
model-J    0.848  16.14    4.36  True         32000  True
model-K    0.877  19.21    2.68  False         8000  True
model-L    0.945  20.85    6.70  False       128000  False
Pareto front of everything: ['model-A', 'model-C', 'model-D', 'model-E', 'model-F', 'model-G', 'model-H', 'model-I', 'model-K', 'model-L'] | brute force agrees: True
after the hard constraints: ['model-A', 'model-H', 'model-I', 'model-J']
their Pareto front:         ['model-A', 'model-H', 'model-I']
best under cost 9.0 and latency 3.5: model-I 0.903
with no filter and a large budget: model-L 0.945 commercial use allowed: False
```

With three attributes, most models are non-dominated (10 of 12 here); the front shrinks when the hard constraints are applied first, and the best choice under a budget is then a single model. Filtering first matters: with a large budget and no filter the best model on quality is model-L, which is not licensed for commercial use and cannot run on premises.

**Why log-probabilities matter.** A scorer for a positive class with 33 percent prevalence is calibrated: when it says 0.8, the class is positive 80 percent of the time. Suppose you need precision of at least 0.9 (few false alarms). With probabilities you can raise the threshold until that holds; with only a hard label you get the one operating point the API chose.

```python
p, y = simulate_classifier()
t, prec, rec = threshold_for_precision(p, y, 0.90)
hp, hr = hard_label_operating_point(p, y)
print(f"hard label only (threshold 0.5): precision {hp:.3f}, recall {hr:.3f}")
print(f"threshold chosen from probabilities ({t:.2f}): precision {prec:.3f}, recall {rec:.3f}")
```

Expected output:

```text
hard label only (threshold 0.5): precision 0.785, recall 0.689
threshold chosen from probabilities (0.72): precision 0.901, recall 0.489
```

The hard label cannot reach the required precision of 0.90 (it gives 0.78); a threshold of 0.72 on the probability does, and still finds nearly half of the positives. If an API gives no probabilities you also lose a way to evaluate it, since you cannot measure its confidence.

### Step 5: the model behind a stable name changes

Providers update models behind the same name. An application that is not re-evaluated will not notice. We simulate a "model" that is evaluated every month on the same 1,000 fixed items; in month 7 its behaviour changes so that it fails about 7 points of the items it used to get right. Each month is compared with month 0 by a paired bootstrap on the same items ([13.13](../13-evaluating-agents/README.md)).

```python
print("month  change vs month 0   95% interval        flagged")
for r in drift_report(change_month=7, months=12):
    print(f"{r['month']:5d}  {r['diff']:+.3f}          [{r['lo']:+.3f}, {r['hi']:+.3f}]   {r['flag']}")
```

Expected output:

```text
month  change vs month 0   95% interval        flagged
    1  +0.008          [+0.000, +0.017]   False
    2  +0.008          [+0.000, +0.017]   False
    3  +0.003          [-0.006, +0.012]   False
    4  +0.008          [-0.000, +0.017]   False
    5  +0.005          [-0.005, +0.015]   False
    6  +0.006          [-0.002, +0.016]   False
    7  -0.077          [-0.095, -0.058]   True
    8  -0.079          [-0.099, -0.060]   True
    9  -0.079          [-0.099, -0.061]   True
   10  -0.074          [-0.093, -0.056]   True
   11  -0.081          [-0.101, -0.063]   True
   12  -0.079          [-0.099, -0.061]   True
```

Months 1 to 6 show small differences whose interval contains zero (the 1 percent of items that flip at random from month to month is noise). From month 7 the interval sits entirely below zero, about eight points lower, and every later month is flagged. The monitor needs three things: a fixed evaluation set, a stored baseline, and a paired comparison, because comparing two unpaired scores on 1,000 items could not see a seven-point drop reliably in the presence of sampling noise.

### Step 6: designing the evaluation pipeline

**Turn-based versus task-based.** A conversation can be scored per assistant turn or by whether the user's task was completed. A user can correct a mistake, so a wrong turn does not always mean a failed task, and a wrong *last* turn cannot be repaired. We simulate dialogues of five turns where each turn is correct 88 percent of the time and a mistake is repaired by the next turn 60 percent of the time:

```python
from eval_pipeline import *

turn, task = simulate_dialogues(2000, turns=5, p_turn_ok=0.88, recover=0.6)
print(f"turn-based score {turn:.3f}   task-based score {task:.3f}")
print("with a user who corrects more reliably (recover 0.95):", [round(v, 3) for v in simulate_dialogues(2000, 5, 0.88, 0.95)])
```

Expected output:

```text
turn-based score 0.885   task-based score 0.826
with a user who corrects more reliably (recover 0.95): [0.886, 0.881]
```

The two scores answer different questions, and they can differ by several points. Pick the one that matches the product's promise, and report the other as a diagnostic.

**Correct is not the same as good.** An answer can contain the right fact and still be rude, rambling or hedged. Criteria must say so:

```python
answers = ["Paris", "The capital is obviously Paris, as I said, just read the map carefully before you ask again.", "I think maybe it is Paris",
           "Paris is the capital of France.", "Lyon"]
print({k: round(v, 2) for k, v in criteria_report(answers, ["Paris"] * 5).items()})
```

Expected output:

```text
{'correct': 0.8, 'concise': 0.8, 'polite': 0.8, 'no hedging': 0.8, 'all criteria': 0.4}
```

Four of five answers are correct, and only two of the five pass every criterion. A correctness-only evaluation would have reported 80 percent for the same system that satisfies only 40 percent of the requirements.

**From a quality rate to a business number.** Suppose 246 of 300 sampled answers were factually consistent, and an answer can be sent without review exactly when it is. With 20,000 tickets a month:

```python
mid, lo, hi = automatable_tickets(246, 300, 20_000)
print(f"automatable tickets per month: {mid:,.0f} (95% interval {lo:,.0f} to {hi:,.0f})")
```

Expected output:

```text
automatable tickets per month: 16,400 (95% interval 15,451 to 17,187)
```

A sample of 300 gives a range of about 1,700 tickets a month either way, and the lower end is the number to plan staffing with.

**A mix of methods.** A cheap automatic classifier can check all traffic, a judge model a sample, and humans a smaller sample still. We compare three methods on 100,000 requests a month with a true failure rate of 8 percent. The classifier misses 40 percent of failures and flags 3 percent of good answers; the judge catches 90 percent and has 5 percent false alarms; humans are right.

```python
methods = [Method("classifier, all traffic", 1.0, 0.0001, 0.6, 0.03), Method("LLM judge, 5% sample", 0.05, 0.01, 0.9, 0.05),
           Method("human review, 0.5% sample", 0.005, 1.5, 1.0, 0.0)]
print(f"{'method':27s} {'items':>7s} {'cost':>7s} {'estimate':>9s} {'+-':>7s} {'bias':>8s}")
for r in method_mix_report(methods):
    print(f"{r['method']:27s} {r['items']:7d} {r['cost']:7.0f} {r['estimate']:9.4f} {r['half_width']:7.4f} {r['bias']:+8.4f}")
```

Expected output:

```text
method                        items    cost  estimate      +-     bias
classifier, all traffic      100000      10    0.0756  0.0016  -0.0044
LLM judge, 5% sample           5000      50    0.1180  0.0089  +0.0380
human review, 0.5% sample       500     750    0.0800  0.0239  +0.0000
```

The classifier's interval is tight (it sees every request) but its estimate is biased by 0.4 points; the judge is cheap per item and over-counts by 3.8 points; humans are unbiased, but 500 reviews give an interval of about 2.4 points either way and cost 75 times the classifier. No single method wins: use the cheap ones for coverage and alarms, and the expensive one to calibrate them.

**Evaluate the evaluator.** A judge model that samples at nonzero temperature gives a different score each time. Run the whole pipeline ten times on the same 200 items and report the spread:

```python
rng = np.random.default_rng(0)
true_quality = list(np.clip(rng.normal(0.7, 0.15, 200), 0, 1))
print("judge temperature   mean score   std across 10 reruns")
for temp in (0.0, 0.3, 0.7, 1.0):
    m, s = rerun_spread(true_quality, temp)
    print(f"{temp:17.1f}   {m:10.3f}   {s:10.4f}")
print("a judge at temperature 0.7 on one item (3 draws):", [round(StochasticJudge(0.7, seed=k).score(0.7), 2) for k in range(3)])
print(f"evaluation spend as a share of total: {eval_cost_share(810, 6000):.1%}")
```

Expected output:

```text
judge temperature   mean score   std across 10 reruns
              0.0        0.702       0.0000
              0.3        0.701       0.0060
              0.7        0.693       0.0133
              1.0        0.680       0.0179
a judge at temperature 0.7 on one item (3 draws): [0.86, 0.93, 1.0]
evaluation spend as a share of total: 11.9%
```

At temperature zero the pipeline repeats exactly; at 0.7 the average score moves by about a point from run to run, which is bigger than many improvements you would be trying to measure. Fix the temperature, or average several runs, before you trust a small difference. Also measure the *cost* of evaluation as a share of what you spend, and the *correlation* between your metrics: two metrics that move together (`metric_correlation`) are one metric, and you can drop the dearer one.

## Use it

For measurement building blocks, the libraries you already know have the functions we wrote: `sklearn.metrics.roc_auc_score` is AUROC and `scipy.stats.bootstrap` gives the interval used in step 5.

```python
from sklearn.metrics import roc_auc_score

print("AUROC:", round(auroc([r[1] for r in rows], [int(r[2]) for r in rows]), 4), round(roc_auc_score([int(r[2]) for r in rows], [r[1] for r in rows]), 4))
```

Expected output:

```text
AUROC: 0.7903 0.7903
```

For standard benchmarks, run a harness such as EleutherAI's `lm-evaluation-harness` or an evaluation framework of your cloud provider (optional, needs downloads, and options change between versions); keep a private set for the decisions that matter.

## Common mistakes

- **Averaging redundant benchmarks.** Four versions of one suite weigh one ability four times. Look at the correlation matrix first.
- **Trusting a saturated benchmark.** If the top models are within a point of each other, it cannot choose between them.
- **Reading a multiple-choice score as a generation score.** Rank-among-options accuracy is higher than write-the-answer accuracy for the same model.
- **Checking only correctness.** A correct answer that is rude, too long or hedged still fails the user. Write criteria for style and format too.
- **Using a self-consistency check as a truth detector.** It finds guesses, not confident falsehoods.
- **Picking a model before the hard constraints.** The best model you are not allowed to use, or cannot run where your data lives, is not a choice.
- **Assuming the model behind the API stays the same.** Keep a fixed evaluation set and a paired comparison running on a schedule.
- **Never testing the judge.** Rerun the judge, and measure its agreement with humans and its cost.

## Summary

- Write criteria before building: domain capability, generation quality, cost and latency, business metrics, each with a way to measure it.
- Public benchmarks mislead through redundancy (four near-copies tilted the average toward one ability), saturation (the top-five spread fell from 0.18 to under 0.01), multiple choice (0.84 versus 0.21 for generation) and contamination (the overall score hid a 62 percent clean-subset accuracy).
- Factual consistency can be checked against a context, against the model's own variability, or against retrieved evidence; each catches errors the others miss, and self-consistency cannot see a consistently wrong belief.
- Report violations and false refusals together for safety; use code for verifiable instructions and a decomposed score for compound ones; check persona for both style and knowledge.
- Filter models by hard attributes, then compare on the Pareto front of quality, cost and latency; prefer APIs that return log-probabilities.
- A model behind a stable name can change silently: a fixed evaluation set with a paired comparison flagged an eight-point drop in the month it happened.
- Mix evaluation methods by cost and bias, choose turn-based or task-based scoring to match the promise, and test the evaluator: at temperature 0.7 the score moved by about a point between reruns.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapters 3 and 4 (evaluation methodology, evaluating AI systems: criteria, model selection, public benchmarks, designing an evaluation pipeline).
- Manakul, P., Liusie, A., Gales, M. J. F. (2023). SelfCheckGPT: zero-resource black-box hallucination detection for generative large language models. *EMNLP 2023*. https://arxiv.org/abs/2303.08896
- Wei, J., Yang, C., Song, X., et al. (2024). Long-form factuality in large language models. https://arxiv.org/abs/2403.18802
- Zhou, J., Lu, T., Mishra, S., et al. (2023). Instruction-following evaluation for large language models. https://arxiv.org/abs/2311.07911
- Qin, Y., Song, K., Hu, Y., et al. (2024). InFoBench: evaluating instruction following ability in large language models. https://arxiv.org/abs/2401.03601
- Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023*. https://arxiv.org/abs/2306.05685
- Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language models are few-shot learners. *NeurIPS 2020*. https://arxiv.org/abs/2005.14165
- Ouyang, L., et al. (2022). Training language models to follow instructions with human feedback. *NeurIPS 2022*. https://arxiv.org/abs/2203.02155
