# 12.19 Evaluating LLMs

> Track: **Core** · Time: ~75 min · Prerequisites: [12.1 Language modeling](../01-language-modeling/README.md), [12.2 Tokenization](../02-tokenization/README.md), [3.14 Information theory](../../03-probability-and-statistics/14-information-theory/README.md), [6.6 Evaluation metrics](../../06-classical-ml/06-evaluation-metrics/README.md)
>
> You will be able to: choose and compute the right metric for a language model (perplexity, exact match, token F1, pass@k), implement the unbiased pass@k estimator and check it against brute force, measure position and length bias in an LLM judge, and test a benchmark for contamination.

**Origin.** Perplexity is the exponential of the cross-entropy of information theory, and has been the standard score of language models since the speech-recognition work of the 1970s. Exact match and token F1 are the answer metrics of the SQuAD reading-comprehension benchmark ([Rajpurkar et al. 2016](#references)). The unbiased pass@k estimator and the functional-correctness view of code evaluation come from the Codex paper ([Chen et al. 2021](#references)). Using a strong LLM as a judge, and its position, verbosity and self-preference biases, were studied by [Zheng et al. 2023](#references). Checking for test items in the training data by n-gram overlap was used in the GPT-3 paper, with 13-grams ([Brown et al. 2020](#references)).

## Why this matters

A model is only as good as your measurement of it. Teams ship regressions because perplexity improved while answers got worse, publish "state of the art" numbers that are inside the noise of a 164-question benchmark, or trust a judge model that simply prefers whatever it reads first. Every metric below has a way to mislead you, and every one of those ways can be demonstrated in a few lines.

## Intuition

Evaluation answers one of three questions, and each has its own family of metrics:

| question | how it is measured | examples | typical trap |
| --- | --- | --- | --- |
| How well does the model predict text? | likelihood of held-out text | perplexity, bits per character | not comparable across tokenizers; says little about usefulness |
| Is the answer right? | compare against a reference or run tests | exact match, token F1, pass@k | brittle matching; a score from few items is noisy |
| Is the answer good (no single right answer)? | a human or another model rates it | LLM-as-judge, pairwise preference | judge biases; agreement with humans must be measured |

On top of all three sits a question about the benchmark itself: did the model see the test items while training? If yes, the score measures memory, not ability.

All demonstrations here use deterministic stand-ins: a character n-gram model for likelihoods, a "fake model" that picks among prewritten code candidates, and a simulated judge whose biases we set ourselves. The point is to understand the metric, so we need to know the ground truth, which a real LLM never gives us. The code is in [`src/`](src/); the same functions work on real model outputs.

## The idea, precisely

**Perplexity.** For a text of T tokens with model probabilities p(x_t | x_<t), the average negative log-likelihood is

```text
NLL = -(1/T) Σ_t ln p(x_t | x_<t)         (nats per token)
perplexity = exp(NLL)
```

It is the effective number of equally likely choices the model hesitates between at each step: a uniform model over V tokens has perplexity V ([12.1](../01-language-modeling/README.md)). It depends on the unit. The same model on the same text has a different per-token perplexity under a tokenizer that cuts the text into fewer, longer tokens, because the total log-likelihood is spread over fewer tokens. To compare models with different tokenizers, divide the total NLL by something tokenizer-free: characters or UTF-8 bytes. Bits per character is `total NLL / ln 2 / number of characters`.

**Exact match and token F1.** First normalise both strings: lowercase, remove punctuation, remove the articles a, an, the, collapse whitespace. Exact match (EM) is 1 if the normalised prediction equals any normalised gold answer. Token F1 treats the prediction and the gold answer as bags of words: with `overlap` the number of shared tokens (each counted at most as often as it appears in both),

```text
precision = overlap / (tokens in prediction)     recall = overlap / (tokens in gold)
F1 = 2 · precision · recall / (precision + recall)
```

and, with several gold answers, the best F1 over them is used. EM is strict; F1 gives partial credit and ignores word order.

**pass@k.** For code, run the model's program against unit tests. pass@k is the probability that at least one of k sampled programs passes. Draw n ≥ k samples per problem and let c be the number that pass. The tempting estimate 1 − (1 − c/n)^k is biased. The unbiased one is

```text
pass@k = 1 − C(n − c, k) / C(n, k)
```

Why: pick k of the n samples uniformly at random. The number of ways to pick k samples that are all wrong is C(n − c, k), out of C(n, k) ways in total, so C(n − c, k) / C(n, k) is the chance that the chosen k all fail. Unbiasedness follows because the n samples are independent draws from the model, so a random k of them are themselves k independent draws: all fail with probability (1 − p)^k, where p is the per-sample pass probability, whatever n is. Taking the expectation over c gives E[C(n − c, k) / C(n, k)] = (1 − p)^k exactly. The plug-in version is biased because (1 − x)^k is convex in x, and by Jensen's inequality E[(1 − c/n)^k] ≥ (1 − p)^k, so the plug-in underestimates pass@k. For large n the binomials are huge, so compute the product form `1 − Π_{i = n−c+1}^{n} (1 − k/i)`, which is what Chen et al. do (they used n = 200).

Its opposite, pass^k = p^k (all k attempts succeed), measures reliability rather than capability; [13.13](../../13-llm-and-agent-engineering/13-evaluating-agents/README.md) uses it for agents.

**Noise.** A benchmark with n items gives an accuracy that is itself an estimate. The Wilson score interval for s successes in n trials (z = 1.96 for 95%) is

```text
centre = (p̂ + z²/2n) / (1 + z²/n),   half-width = z · sqrt(p̂(1 − p̂)/n + z²/4n²) / (1 + z²/n)
```

**LLM-as-judge.** For open-ended answers, a judge model is shown two answers, X first and Y second, and says which is better. [Zheng et al. 2023](#references) found three systematic biases in strong LLM judges: *position bias* (favouring the first or second slot), *verbosity bias* (favouring longer answers) and *self-enhancement bias* (favouring answers written by the judge's own model family). Position bias is measured by showing the same pair in both orders and counting verdicts that flip. It can be cancelled by judging both orders and counting only consistent wins. Length and self-preference biases survive swapping, because they follow the answer, not the slot. Whether a judge can be trusted is a measurement: compare its labels with human labels using chance-corrected agreement, Cohen's kappa, κ = (p_o − p_e) / (1 − p_e), where p_o is observed agreement and p_e the agreement expected if both raters labelled independently with their own label frequencies.

**Contamination.** If test items (or near copies) are in the training set, the score is inflated. The simple detector flags a test item when a large share of its word n-grams also occur in the training data. Too small an n flags innocent items that merely share phrasing; too large an n misses items that were lightly reworded.

## Build it

### Step 1: perplexity and its unit

We train character n-gram models on the Shakespeare text of [12.1](../01-language-modeling/README.md) and score them on the held-out last 10%.

```python
import math
from eval_metrics import bits_per_unit, perplexity
from ngram_ppl import CharNgram

text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()
split = int(0.9 * len(text))
train, val = text[:split], text[split:]
alphabet = "".join(sorted(set(text)))
print(f"alphabet {len(alphabet)}, train {len(train):,} chars, val {len(val):,} chars")
for order in (1, 2, 3, 4):
    lm = CharNgram(order, alphabet, k=0.01).fit(train)
    nlls = lm.nlls(val)
    print(f"order {order}: perplexity per character {perplexity(nlls):6.2f}, bits per character {bits_per_unit(sum(nlls), len(nlls)):.3f}")
```

Expected output:

```text
alphabet 62, train 269,881 chars, val 29,987 chars
order 1: perplexity per character  29.94, bits per character 4.904
order 2: perplexity per character  11.99, bits per character 3.584
order 3: perplexity per character   6.67, bits per character 2.737
order 4: perplexity per character   5.22, bits per character 2.384
```

(The model of order m conditions on m − 1 characters, and the first m − 1 validation characters have no full context and are skipped, hence 29,984 scored characters below.) Longer context, lower perplexity. Now the unit problem: keep the order-4 model's total NLL on the validation text, and pretend that three different tokenizers cut the same text into tokens of 1, 2 and 4 characters on average. The total log-likelihood is the same, so the model is the same.

```python
total_nll = sum(nlls)                       # the order-4 model's total NLL on the validation text
n_chars = len(nlls)
for chars_per_token in (1, 2, 4):
    n_tokens = n_chars / chars_per_token
    print(f"{chars_per_token} characters per token: {n_tokens:9,.0f} tokens, perplexity per token {math.exp(total_nll / n_tokens):9.2f}, bits per character {bits_per_unit(total_nll, n_chars):.3f}")
```

Expected output:

```text
1 characters per token:    29,984 tokens, perplexity per token      5.22, bits per character 2.384
2 characters per token:    14,992 tokens, perplexity per token     27.25, bits per character 2.384
4 characters per token:     7,496 tokens, perplexity per token    742.43, bits per character 2.384
```

Per-token perplexity grows from 5.22 to 742 for an identical model (it is the per-character perplexity raised to the number of characters per token), while bits per character does not move. Never compare perplexities across tokenizers.

### Step 2: exact match and token F1

```python
from eval_metrics import best_f1, exact_match

cases = [("The Eiffel Tower", ["Eiffel Tower"]), ("Paris, France", ["Paris"]), ("in 1969", ["1969"]),
         ("Neil Armstrong", ["Buzz Aldrin"]), ("Armstrong", ["Neil Armstrong", "Armstrong"])]
for pred, golds in cases:
    print(f"{pred!r:22} em {exact_match(pred, golds):.0f}  f1 {best_f1(pred, golds):.2f}")
```

Expected output:

```text
'The Eiffel Tower'     em 1  f1 1.00
'Paris, France'        em 0  f1 0.67
'in 1969'              em 0  f1 0.67
'Neil Armstrong'       em 0  f1 0.00
'Armstrong'            em 1  f1 1.00
```

The article and capital letters are ignored. "Paris, France" against "Paris": one shared token out of two predicted and one gold, precision 1/2, recall 1, F1 = 2/3. EM calls it wrong; F1 gives partial credit. Both are blind to meaning: a correct answer phrased differently ("the capital of France") scores 0 on both. That is why open-ended answers need a judge.

### Step 3: pass@k, checked against brute force

A model produced n = 5 programs for a problem, and 2 passed the tests. For k = 3 there are C(5, 3) = 10 subsets of three samples; the only one with no passing sample is the three failing programs together, so pass@3 = 1 − 1/10 = 0.9.

```python
from eval_metrics import expected_estimates, pass_at_k, pass_at_k_brute_force, plug_in_pass_at_k

correct = [True, True, False, False, False]
print("unbiased pass@3:", pass_at_k(5, 2, 3), "| brute force over all 10 subsets:", pass_at_k_brute_force(correct, 3),
      "| plug-in:", round(plug_in_pass_at_k(5, 2, 3), 3))
p, n, k = 0.3, 10, 5
unbiased, plug = expected_estimates(p, n, k)
print(f"true pass@{k} = {1 - (1 - p) ** k:.4f}; mean of unbiased {unbiased:.4f}; mean of plug-in {plug:.4f}")
```

Expected output:

```text
unbiased pass@3: 0.9 | brute force over all 10 subsets: 0.9 | plug-in: 0.784
true pass@5 = 0.8319; mean of unbiased 0.8319; mean of plug-in 0.7597
```

The closed form equals brute force over every subset. The second line averages each estimator over every possible c (a binomial with n = 10 samples and per-sample pass probability p = 0.3), so no random noise is involved: the unbiased estimator averages to exactly the true 1 − (1 − p)^5, and the plug-in lands at 0.7597, too low.

Next, a fake model on a miniature code benchmark. For each of three problems there are four candidate programs (one or two correct) stored in [`code_eval.py`](src/code_eval.py), and the fake model writes candidate i with fixed probabilities 0.4, 0.25, 0.2, 0.15. We draw n = 10 samples, run the hidden tests on each, and estimate pass@1 and pass@5. Because we know the weights, we also know the exact pass@5. The programs are strings written in this chapter, which is the only reason running them with `exec` is acceptable; never `exec` model output outside a sandbox (a container or VM with no network and resource limits).

```python
import random
from code_eval import PROBLEMS, passes_tests

rng = random.Random(0)
weights = [0.4, 0.25, 0.2, 0.15]
n = 10
print("problem          c/n  pass@1  pass@5  exact pass@5 for this model")
for name, prob in PROBLEMS.items():
    drawn = rng.choices(range(4), weights=weights, k=n)
    flags = [passes_tests(prob["candidates"][i], "f", prob["cases"]) for i in drawn]
    c = sum(flags)
    true_p = sum(w for i, w in enumerate(weights) if passes_tests(prob["candidates"][i], "f", prob["cases"]))
    print(f"{name:15s} {c:2d}/{n}  {pass_at_k(n, c, 1):.2f}    {pass_at_k(n, c, 5):.2f}    {1 - (1 - true_p) ** 5:.3f} (p = {true_p:.2f})")
```

Expected output:

```text
problem          c/n  pass@1  pass@5  exact pass@5 for this model
is_even          2/10  0.20    0.78    0.922 (p = 0.40)
second_largest   6/10  0.60    1.00    0.982 (p = 0.55)
count_vowels     2/10  0.20    0.78    0.922 (p = 0.40)
```

With only ten samples per problem the estimates scatter around the exact values (2 of 10 correct when the true rate is 0.4 is an ordinary draw). The estimator is unbiased, not low-variance: the remedy is more samples, which is why Chen et al. used n = 200. Also note that `pass@1` is just the fraction correct, while `pass@5` rewards a model that is right sometimes: the metric you report must match how the model will be used (one shot, or generate-and-test).

### Step 4: the noise in a benchmark score

HumanEval has 164 problems ([Chen et al. 2021](#references)). Suppose two models solve 82 and 87 of them.

```python
from eval_metrics import wilson_interval

for solved in (82, 87):
    lo, hi = wilson_interval(solved, 164)
    print(f"{solved}/164 = {solved / 164:.3f}, 95% interval [{lo:.3f}, {hi:.3f}]")
```

Expected output:

```text
82/164 = 0.500, 95% interval [0.424, 0.576]
87/164 = 0.530, 95% interval [0.454, 0.605]
```

A three-point gap is far inside a fifteen-point-wide interval. Report intervals, and when comparing two models on the same items prefer a paired comparison (count the items where only one model is right).

### Step 5: a biased judge

The simulated judge in [`judge_bias.py`](src/judge_bias.py) sees answers X (first) and Y (second) and picks the first with probability sigmoid(skill · (q_X − q_Y) + position_bias + length_bias · ln(len_X / len_Y)), where q is the true quality. The three numbers are chosen by us, not measured from a real model; the point is how such biases show up and what removes them. First position bias, with a judge that has skill 2 and a position bias of 0.6.

```python
from judge_bias import Answer, JudgeParams, inconsistency_rate, p_a_wins_single_order, p_first_wins, score_a_both_orders

same = Answer(quality=0.0, length=100.0)
biased = JudgeParams(skill=2.0, position_bias=0.6)
print("identical answers, A shown first -> P(A wins) =", round(p_a_wins_single_order(same, same, biased), 3))
print("judged in both orders -> A's score:", round(score_a_both_orders(same, same, biased), 3),
      "| inconsistent verdicts:", round(inconsistency_rate(same, same, biased), 3))
better, worse = Answer(0.5, 100.0), Answer(0.0, 100.0)
print("better answer shown first :", round(p_first_wins(better, worse, biased), 3))
print("better answer shown second:", round(1 - p_first_wins(worse, better, biased), 3))
```

Expected output:

```text
identical answers, A shown first -> P(A wins) = 0.646
judged in both orders -> A's score: 0.5 | inconsistent verdicts: 0.542
better answer shown first : 0.832
better answer shown second: 0.599
```

On two identical answers the judge picks the first one 64.6% of the time, and when we judge both orders (two independent calls), 54.2% of the verdicts flip (an unbiased judge that is unsure between two identical answers would already flip 50% of the time, so the bias is the excess over 50%, together with the 64.6% first-slot rate). Judging both orders and scoring 1 for two wins, 0 for two losses and 0.5 for a split removes this bias: identical answers score exactly 0.5. The same judge is right 83.2% of the time when the better answer comes first, but only 59.9% when it comes second. If you always put your own model first, you inflate your score.

Swapping does not cancel a bias that follows the answer. Add a length bias of 0.8 and give the first answer twice the words of the second but no better quality:

```python
lazy = JudgeParams(skill=2.0, position_bias=0.6, length_bias=0.8)
padded = Answer(quality=0.0, length=200.0)
print("padded answer vs equal one, both orders:", round(score_a_both_orders(padded, same, lazy), 3))
```

Expected output:

```text
padded answer vs equal one, both orders: 0.624
```

It scores 0.624 instead of 0.5. Real judges show this too ([Zheng et al. 2023](#references)); mitigations are length-controlled comparison, rubric-based scoring and a judge from a different model family than the models being judged (to avoid self-preference). Finally, trust is measured against humans. Suppose human labels say "good" for 90 of 100 answers, and a judge agrees on 90 of the 100:

```python
from judge_bias import cohen_kappa

human = [1] * 90 + [0] * 10
judge = [1] * 88 + [0] * 2 + [1] * 8 + [0] * 2
agree = sum(h == j for h, j in zip(human, judge)) / 100
print(f"raw agreement {agree:.2f}, Cohen's kappa {cohen_kappa(human, judge):.3f}")
```

Expected output:

```text
raw agreement 0.90, Cohen's kappa 0.242
```

Ninety percent raw agreement sounds good, but both raters say "good" most of the time, so chance alone agrees about 87% of the time, and kappa is only 0.24. Always report a chance-corrected number.

### Step 6: contamination

The test set is 40 templated arithmetic word problems, and the "web" is 500 other problems from the same template generator (so they share phrasing but not numbers). We flag a test item when more than half of its word n-grams occur in the training data.

```python
from contamination import build_index, flag_contaminated, light_edit, make_problem

rng = random.Random(0)
test_set = [make_problem(rng) for _ in range(40)]
web = [make_problem(rng) for _ in range(500)]
print(test_set[0])
for label, leaked in [("clean", []), ("40 verbatim copies", test_set)]:
    idx = build_index(web + leaked, 13)
    print(f"{label:20s} flagged {sum(flag_contaminated(test_set, idx, 13, threshold=0.5))} of 40")
for n in (5, 8, 13):
    idx = build_index(web, n)
    print(f"clean data, n = {n:2d}: {sum(flag_contaminated(test_set, idx, n, threshold=0.5))} of 40 flagged (false alarms)")
for rate in (0.05, 0.1, 0.2):
    edited = [light_edit(t, rate, random.Random(100 + i)) for i, t in enumerate(test_set)]
    flagged = []
    for n in (5, 13):
        idx = build_index(web + edited, n)
        flagged.append(sum(flag_contaminated(test_set, idx, n, threshold=0.5)))
    print(f"leak with {rate:.0%} of words replaced: flagged {flagged[0]} of 40 at n = 5, {flagged[1]} of 40 at n = 13")
```

Expected output:

```text
Tomas has 964 apples and buys 494 more at the fair, then gives 99 to a friend. How many apples does Tomas have now?
clean                flagged 0 of 40
40 verbatim copies   flagged 40 of 40
clean data, n =  5: 35 of 40 flagged (false alarms)
clean data, n =  8: 5 of 40 flagged (false alarms)
clean data, n = 13: 0 of 40 flagged (false alarms)
leak with 5% of words replaced: flagged 40 of 40 at n = 5, 19 of 40 at n = 13
leak with 10% of words replaced: flagged 40 of 40 at n = 5, 8 of 40 at n = 13
leak with 20% of words replaced: flagged 38 of 40 at n = 5, 0 of 40 at n = 13
```

Three lessons. Verbatim copies are caught at any n. With n = 5 the detector is useless here: 35 of 40 clean items are flagged because the problems share template phrasing, so a flag at n = 5 says nothing. At n = 13 there are no false alarms, but replacing just 5% of the words of each leaked item (about one word in twenty) lets 21 of the 40 slip through, 10% lets 32 slip through, and at 20% none is caught, although the numbers and the structure are still the leaked problem. This is why GPT-3-style 13-gram filtering is a floor, not a guarantee ([Brown et al. 2020](#references)); the more robust remedies are test sets kept private or written after the training cutoff.

## Use it

Each from-scratch function has a standard counterpart. Perplexity is the exponential of PyTorch's cross-entropy; kappa and the Wilson interval are in scikit-learn and statsmodels; pass@k can be checked against `math.comb`.

```python
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.proportion import proportion_confint

g = torch.Generator().manual_seed(0)
logits, targets = torch.randn(30, 50, generator=g), torch.randint(0, 50, (30,), generator=g)
nll = F.cross_entropy(logits, targets, reduction="none").tolist()
print("perplexity:", round(perplexity(nll), 4), round(math.exp(F.cross_entropy(logits, targets).item()), 4))
print("kappa:", round(cohen_kappa(human, judge), 4), round(cohen_kappa_score(human, judge), 4))
print("Wilson 82/164:", np.round(wilson_interval(82, 164), 3), np.round(proportion_confint(82, 164, method="wilson"), 3))
print("pass@3:", pass_at_k(5, 2, 3), 1 - math.comb(3, 3) / math.comb(5, 3))
```

Expected output:

```text
perplexity: 96.8134 96.8134
kappa: 0.2424 0.2424
Wilson 82/164: [0.424 0.576] [0.424 0.576]
pass@3: 0.9 0.9
```

In real projects you would use an evaluation harness instead of hand-written loops. The EleutherAI `lm-evaluation-harness` runs many standard benchmarks against Hugging Face models (optional; it downloads models and datasets, so it does not run in the book, and its options change between versions):

```python
# no-run
# shell command, shown for reference:
#   lm_eval --model hf --model_args pretrained=gpt2 --tasks hellaswag --batch_size 8
# The metrics reported there are the ones in this chapter: accuracy, normalised accuracy, perplexity, exact match.
```

## Common mistakes

- **Comparing perplexities across tokenizers or datasets.** Per-token perplexity depends on how the text is cut. Compare bits per character or byte, on the same held-out text.
- **Using the plug-in estimate of pass@k.** It underestimates. Sample n ≥ k programs, count c, and use the unbiased formula; with n = k the formula reduces to "1 if any sample passes".
- **Reporting a benchmark score without its uncertainty.** On a few hundred items, differences of a few points are noise. Report an interval, and prefer paired comparisons.
- **Trusting a judge you did not calibrate.** Check position bias with both orders, check length against quality, use a judge from a different family than the models under test, and measure agreement with humans using kappa.
- **Assuming "not flagged" means "not contaminated".** N-gram overlap misses paraphrases and translations, and a small n produces false alarms. Prefer held-out or freshly written test sets for decisions that matter.
- **Running model-written code with `exec` on your machine.** Use a sandbox.

## Summary

- Perplexity = exp(mean NLL per token); it is unit-dependent, so compare models with different tokenizers by bits per character or byte.
- Exact match is strict; token F1 gives partial credit; both need normalisation and both miss paraphrases.
- Unbiased pass@k = 1 − C(n − c, k) / C(n, k) from n ≥ k samples with c correct; the plug-in 1 − (1 − c/n)^k is biased low (Jensen). Its reliability counterpart is pass^k = p^k (all k succeed, 13.13).
- A benchmark score is an estimate: attach a confidence interval, and compare models on the same items.
- LLM judges show position, verbosity and self-preference biases; swapping orders cancels only the first. Calibrate against humans with Cohen's kappa.
- Contamination checks by n-gram overlap trade false alarms (small n) against misses (large n or paraphrase).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Chen, M., Tworek, J., Jun, H., et al. (2021). Evaluating large language models trained on code. https://arxiv.org/abs/2107.03374
- Rajpurkar, P., Zhang, J., Lopyrev, K., Liang, P. (2016). SQuAD: 100,000+ questions for machine comprehension of text. *EMNLP 2016*. https://arxiv.org/abs/1606.05250
- Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS 2023 Datasets and Benchmarks*. https://arxiv.org/abs/2306.05685
- Brown, T. B., Mann, B., Ryder, N., et al. (2020). Language models are few-shot learners. *NeurIPS 2020*. https://arxiv.org/abs/2005.14165
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement* 20(1), 37-46.
- Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association* 22(158), 209-212.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. (Chapters on evaluation methodology.)
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.
