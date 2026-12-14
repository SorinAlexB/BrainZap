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

### Overlap metrics for generated text, and benchmark families

**BLEU** ([Papineni et al. 2002](#references)) scores a candidate against reference texts by the share of its n-grams found in a reference. For n = 1 to 4, the *clipped precision* p_n counts each candidate n-gram at most as many times as it occurs in the reference (so repeating a matching word cannot raise it). BLEU = BP · exp((1/4) Σ log p_n), where the brevity penalty BP = 1 if the candidate is at least as long as the reference and exp(1 − ref length / candidate length) otherwise (without it, a one-word candidate that matches would score 1). **ROUGE** ([Lin 2004](#references)) is recall-oriented: ROUGE-N is the share of the reference's n-grams found in the candidate, with precision and an F score alongside; ROUGE-L uses the longest common subsequence, which tolerates inserted words. **BERTScore** ([Zhang et al. 2020](#references)) replaces exact match by similarity of contextual embeddings: each candidate token is matched greedily to its most similar reference token (cosine), and the average gives precision; the reverse gives recall. All three need references, and none checks whether the text is true.

**Benchmark families.** MMLU asks about 57 subjects as four-way multiple choice; GLUE is a set of sentence-level understanding tasks scored with accuracy and correlation; TruthfulQA asks questions on which imitation of human text tends to give false answers; GSM8K has grade-school maths word problems with an exact numeric answer; HellaSwag asks for the most plausible continuation of an everyday scene; HumanEval checks generated code against unit tests (pass@k, Step 3). Multiple-choice benchmarks are usually scored without any generation: for each choice the evaluator computes the model's log-probability of the choice text given the question and picks the largest. The *sum* over the choice's tokens favours short choices, because every extra token multiplies the probability by a number below 1, so harnesses also report a length-normalised accuracy (`acc_norm`: log-probability divided by the number of characters or bytes). **Leaderboards** aggregate several benchmarks, by mean score or mean rank, and the two can disagree. Published leaderboards invite optimisation toward the test: models and training sets get tuned until the number rises, which is Goodhart's law ("when a measure becomes a target it ceases to be a good measure"; see [12.14](../14-rlhf/README.md) on over-optimising a proxy) and one more reason for the contamination checks of Step 6.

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

### Step 7: BLEU, ROUGE and BERTScore

[`src/text_overlap_metrics.py`](src/text_overlap_metrics.py) implements the three metrics. First a hand-checkable case, then the toy language of [12.3](../03-encoder-models-bert/README.md): for a reference sentence we score three candidates, a *paraphrase* (every content word replaced by its synonym, so the meaning is the same), a *role swap* (the same words with the first and last noun exchanged, so the meaning is wrong) and a sentence about *another topic*. BERTScore uses a 12.3 encoder pretrained with masked-language modelling (about 15 seconds).

```python
import random
import numpy as np
import torch
from text_overlap_metrics import (bertscore, bleu, pretrain_encoder, rouge_l, rouge_n, swap_first_last_noun)
from toy_topics import TOPIC_NAMES, WordVocab, paraphrase, sentence

cand, ref = "the cat sat on the mat".split(), "the cat is on the mat".split()
print("BLEU", round(bleu(cand, [ref]), 3), "(no 4-gram matches, so 0)  smoothed", round(bleu(cand, [ref], smooth=True), 3))
print("ROUGE-1", {k: round(v, 3) for k, v in rouge_n(cand, ref, 1).items()}, " ROUGE-L F", round(rouge_l(cand, ref)["f"], 3))
print("identical strings: BLEU", bleu(ref, [ref]), " ROUGE-L F", rouge_l(ref, ref)["f"])

torch.set_num_threads(1)  # training results then do not depend on the machine's thread count
vocab = WordVocab()
encoder = pretrain_encoder(vocab)
rng = random.Random(0)
rows = {"paraphrase": [], "role swap": [], "other topic": []}
examples = {}
while len(rows["role swap"]) < 200:
    t = rng.randrange(4)
    ref_s = sentence(rng, TOPIC_NAMES[t])
    swapped = swap_first_last_noun(ref_s)
    if swapped is None or any(w in paraphrase(ref_s) for w in ref_s if w not in ("the", "here", "today")):
        continue
    other = sentence(rng, TOPIC_NAMES[(t + 1 + rng.randrange(3)) % 4])
    for name, c in [("paraphrase", paraphrase(ref_s)), ("role swap", swapped), ("other topic", other)]:
        rows[name].append([bleu(c, [ref_s], smooth=True), rouge_n(c, ref_s, 1)["f"], rouge_l(c, ref_s)["f"],
                           bertscore(c, ref_s, encoder, vocab)["f1"]])
        examples.setdefault(name, (ref_s, c))
print("reference:", " ".join(examples["paraphrase"][0]))
for name, (_, c) in examples.items():
    print(f"  {name:12s}", " ".join(c))
print(f"\n{'candidate':12s}   BLEU  ROUGE-1  ROUGE-L  BERTScore")
for name, vals in rows.items():
    print(f"{name:12s}  {np.mean(vals, axis=0)[0]:5.3f}  {np.mean(vals, axis=0)[1]:7.3f}  {np.mean(vals, axis=0)[2]:7.3f}  {np.mean(vals, axis=0)[3]:9.3f}")
```

```text
BLEU 0.0 (no 4-gram matches, so 0)  smoothed 0.42
ROUGE-1 {'precision': 0.833, 'recall': 0.833, 'f': 0.833}  ROUGE-L F 0.833
identical strings: BLEU 1.0  ROUGE-L F 1.0
reference: the chilly sky freezes the forecast
  paraphrase   the cold heavens chills the prediction
  role swap    the chilly forecast freezes the sky
  other topic  the player tosses near the skilled arena here

candidate      BLEU  ROUGE-1  ROUGE-L  BERTScore
paraphrase    0.226    0.352    0.352      0.993
role swap     0.366    1.000    0.676      0.998
other topic   0.200    0.311    0.311      0.511
```

The hand-checkable case first: the candidate shares five of six unigrams with the reference (ROUGE-1 precision and recall 5/6 = 0.833), but it shares no 4-gram, so unsmoothed BLEU is exactly 0; add-one smoothing of the empty orders gives 0.42. Short sentences are why sentence-level BLEU is usually smoothed or computed over a whole corpus.

The table shows what each metric rewards. The *paraphrase*, which means the same as the reference, scores low on BLEU (0.23) and ROUGE (0.35), because it shares only function words with the reference, yet its BERTScore is 0.993: the encoder gives synonyms nearly identical contextual vectors. The *role swap* is a wrong answer (the subject and the object are exchanged) made of exactly the reference's words: its ROUGE-1 is 1.000, its BLEU 0.37 and its BERTScore 0.998, all higher than the correct paraphrase on the two overlap metrics. ROUGE-L (0.68) sees the order change a little, and BERTScore does not see it at all, since a greedy match of tokens ignores who did what to whom. A sentence about *another topic* is correctly low on all four (BERTScore 0.51), though its BLEU of 0.20 is not far below the paraphrase's. So overlap metrics reward copying and reordering, embedding metrics reward similar vocabulary, and no reference-based score reads meaning: use them as cheap regression checks, and check the things that matter (facts, tests, a judge or people) another way.

### Step 8: multiple choice by log-likelihood, and aggregating benchmarks

[`src/mc_scoring.py`](src/mc_scoring.py) scores multiple-choice items the way harnesses do. The 12.7 GPT is trained on sentences such as `the animal that barks is the dog.` (sixteen facts, answers of 3 to 12 characters). An item gives the prompt and four choices, one of them right; the score of a choice is the sum of the log-probabilities of its characters (full stop included) given the prompt. We train at three budgets to see how the metrics behave while the model is still learning, and add the trivial baseline that always picks the shortest choice.

```python
import torch
from mc_scoring import (GPT, CharTokenizer, GPTConfig, continuation_logprob, evaluate_mc, facts_corpus, make_items,
                        mean_rank, pick, train_gpt)

torch.set_num_threads(1)  # training results then do not depend on the machine's thread count
corpus_text = facts_corpus()
tok = CharTokenizer(corpus_text)
data = torch.tensor(tok.encode(corpus_text))
items = make_items(100, seed=1)
shortest = np.mean([min(range(4), key=lambda i: len(ch[i])) == gold for _, ch, gold in items])
print(f"always the shortest choice: {shortest:.2f}   chance 0.25")
prompt, choices, gold = items[0]
print("example:", prompt + "[", " | ".join(choices), "]  gold:", choices[gold])

print(f"{'steps':>6}  {'acc':>5}  {'acc_norm':>8}")
for steps in (160, 220, 300):
    torch.manual_seed(0)
    gpt = GPT(GPTConfig(vocab_size=tok.vocab_size, context_length=64, d_model=64, n_heads=4, n_layers=2))
    train_gpt(gpt, data, steps=steps)
    res = evaluate_mc(lambda p, c: continuation_logprob(gpt, tok, p, c), items)
    print(f"{steps:>6}  {res['acc']:5.2f}  {res['acc_norm']:8.2f}")
    if steps == 160:
        early = gpt
scores = [continuation_logprob(early, tok, prompt, c) for c in choices]
print("item 0 at 160 steps, sum of log-probs", [round(s, 1) for s in scores], " per character", [round(s / len(c), 2) for s, c in zip(scores, choices)])

# Aggregating benchmarks: invented scores of three models on four benchmarks (illustrative numbers, not measurements).
scores_table = np.array([[0.60, 0.60, 0.60, 0.20],      # model A: good on three benchmarks, poor on one
                         [0.55, 0.55, 0.55, 0.50],      # model B: steady
                         [0.50, 0.50, 0.50, 0.70]])     # model C: weaker on three, strong on one
print("\nmean score per model:", scores_table.mean(1).round(3).tolist(), " mean rank:", mean_rank(scores_table).round(2).tolist())
```

```text
always the shortest choice: 0.33   chance 0.25
example: the largest land animal is the [ elephant. | tortoise. | kangaroo. | cat. ]  gold: elephant.
 steps    acc  acc_norm
   160   0.36      0.52
   220   0.67      0.84
   300   1.00      1.00
item 0 at 160 steps, sum of log-probs [-7.1, -23.0, -18.6, -6.6]  per character [-0.79, -2.56, -2.06, -1.66]

mean score per model: [0.5, 0.538, 0.55]  mean rank: [1.5, 2.0, 2.5]
```

Training budget changes the picture. The trivial rule "pick the shortest choice" scores 0.33 here. A model trained for 160 steps scores 0.36 by summed log-probability, hardly better than that rule, and 0.52 by length-normalised accuracy: for item 0 the sums put the short wrong choice `cat.` (-6.6) almost level with the right `elephant.` (-7.1), and the per-character values (-1.66 against -0.79) correct that. At 220 steps the gap is still 0.67 against 0.84, and once the model knows every fact (300 steps) both reach 1.00 and the choice of normalisation no longer matters. The lesson is not that one is always better but that the two can disagree, so report which one you used (harnesses report both, and byte-normalised variants), and be suspicious of a benchmark comparison between models of very different training that uses only the sum.

The last lines show aggregation. With these invented scores model C has the highest mean (0.55) because of one strong benchmark and model A the best mean rank (1.5) because it wins three of four. Neither summary is wrong; they answer different questions, which is why leaderboards must say how they aggregate, and why a single rank should not stand in for the benchmarks you actually care about.

### Step 9: arena-style pairwise comparison, Elo and Bradley-Terry

Chatbot Arena-style evaluation shows a person two anonymous answers and asks which is better; a rating system turns the votes into a ranking. [`src/arena_rating.py`](src/arena_rating.py) simulates six models with latent skills 0, 0.3, 0.6, 1.0, 1.5 and 2.0 in Bradley-Terry units (a voter prefers model i over j with probability σ(sᵢ − sⱼ)). Two ways to rate: *online Elo*, which updates ratings vote by vote with step size K, and the *Bradley-Terry maximum likelihood*, fitted on all votes at once with the loss of [12.14](../14-rlhf/README.md) and converted to the Elo scale (one unit is 400/ln 10 = 174 points). Elo's expected score for a rating gap Δ is 1 / (1 + 10^(−Δ/400)), which is σ(Δ ln 10 / 400).

```python
from arena_rating import (ELO_SCALE, bootstrap_intervals, bradley_terry, expected_score, kendall_tau, online_elo,
                          simulate_votes)

skills = np.array([0.0, 0.3, 0.6, 1.0, 1.5, 2.0])
print("expected score at +100 Elo:", round(expected_score(100), 3), "  at +400:", round(expected_score(400), 3))
print(f"\n{'votes':>6}  Kendall tau with the true order (mean of 20 simulations)")
print(f"{'':6}  {'Bradley-Terry':>14} {'Elo K=32':>9} {'Elo K=4':>8}")
for n in (50, 200, 1000, 5000):
    taus = [[kendall_tau(f(simulate_votes(skills, n, seed=s)), skills) for s in range(20)] for f in
            (lambda v: bradley_terry(v, 6), lambda v: online_elo(v, 6, 32.0), lambda v: online_elo(v, 6, 4.0))]
    print(f"{n:>6}  {np.mean(taus[0]):14.3f} {np.mean(taus[1]):9.3f} {np.mean(taus[2]):8.3f}")

votes = simulate_votes(skills, 2000, seed=0)
rng = np.random.default_rng(0)
print("\nspread of Elo ratings when the same 2000 votes arrive in a different order (mean std over models):")
for k in (4, 32, 128):
    ratings = [online_elo(votes[rng.permutation(len(votes))], 6, k) for _ in range(10)]
    print(f"  K={k:<3}  {np.std(ratings, axis=0).mean():6.1f} Elo points")

bt = bradley_terry(votes, 6) * ELO_SCALE
lo, hi = bootstrap_intervals(votes, 6, reps=100)
true = skills * ELO_SCALE - (skills * ELO_SCALE).mean()
print("\nmodel  true  BT estimate  95% bootstrap interval")
for i in range(6):
    print(f"{i:>5}  {true[i]:5.0f}  {bt[i]:11.0f}  [{lo[i] * ELO_SCALE:5.0f}, {hi[i] * ELO_SCALE:5.0f}]")
```

```text
expected score at +100 Elo: 0.64   at +400: 0.909

 votes  Kendall tau with the true order (mean of 20 simulations)
         Bradley-Terry  Elo K=32  Elo K=4
    50           0.733     0.713    0.727
   200           0.900     0.847    0.867
  1000           1.000     0.893    1.000
  5000           1.000     0.880    1.000

spread of Elo ratings when the same 2000 votes arrive in a different order (mean std over models):
  K=4      10.7 Elo points
  K=32     42.1 Elo points
  K=128   122.4 Elo points

model  true  BT estimate  95% bootstrap interval
    0   -156         -141  [ -163,  -117]
    1   -104          -93  [ -118,   -73]
    2    -52          -47  [  -70,   -28]
    3     17            9  [  -14,    29]
    4    104           81  [   64,   104]
    5    191          190  [  165,   213]
```

Bradley-Terry recovers the true ordering as votes accumulate: Kendall tau 0.73 at 50 votes, 0.90 at 200 and 1.00 from 1,000 votes on, where every pair of models is in the right order. Online Elo with K = 32 stops improving at about 0.88 to 0.89: the step size makes every vote move the ratings by a lot, so the final ratings reflect the last few hundred votes and the order of arrival, not just the totals. Shuffling the same 2,000 votes moves each rating by 42 points on average at K = 32 and by 122 at K = 128, against 11 at K = 4. A small K reaches tau 1.00 from 1,000 votes on, like the maximum likelihood, but adapts slowly. This is why the Arena moved from online Elo to a Bradley-Terry fit: it does not depend on the order, and it gives the bootstrap intervals in the last table, which are 40 to 50 Elo points wide at 2,000 votes and contain the true score of every model (model 4's, 104, sits exactly at the upper end of its interval). At 2,000 votes the intervals of neighbouring models barely touch (models 0 and 1) or are apart; intervals shrink in proportion to one over the square root of the number of votes, so with a few hundred votes neighbours would overlap, which a leaderboard that prints only a rank hides. Ratings from simulated voters with a fixed skill say nothing about how human voters behave: real voters have preferences about length and style that are not skill.

### Step 10: what perplexity tells you, and what it does not

Perplexity is the exponential of the average negative log-likelihood, so it measures how well a model predicts *raw text*. [`src/perplexity_uses.py`](src/perplexity_uses.py) trains the 12.7 character GPT on Shakespeare for 500 steps, with three 64-character passages planted 300 times each in the training text, as stand-ins for memorised material. Four things follow.

**It depends on how much context the model sees, and on the unit.** Show the same model one, four, sixteen or sixty-three characters of history before predicting a character, and score the average over held-out text. The unit matters too: the per-character perplexity of Step 1 becomes a per-word perplexity by exponentiating total NLL over the number of words.

```python
import math, random
from perplexity_uses import (GPT, CharTokenizer, GPTConfig, doc_perplexity, gibberish, instruction_text,
                             nll_given_context, plant_documents, split_documents, train_gpt)

secrets = split_documents(train[-20000:])[:3]                     # three passages to be memorised
planted = plant_documents(train, secrets, copies=300)
tok_ppl = CharTokenizer(text)
torch.manual_seed(0)
base_gpt = GPT(GPTConfig(vocab_size=tok_ppl.vocab_size, context_length=64, d_model=64, n_heads=4, n_layers=2))
train_gpt(base_gpt, torch.tensor(tok_ppl.encode(planted)), steps=500)
base_gpt.eval()

val_ids = torch.tensor(tok_ppl.encode(val))
print("perplexity per character after c characters of context:")
for c in (1, 4, 16, 63):
    print(f"  c = {c:>2}: {math.exp(nll_given_context(base_gpt, val_ids, c)):6.2f}")
n_words = len(val.split())
print(f"order-4 n-gram on the same text: {perplexity(nlls):.2f} per character, "
      f"{math.exp(sum(nlls) / n_words):.1f} per word ({n_words:,} words, {len(nlls) / n_words:.1f} characters per word)")
```

```text
perplexity per character after c characters of context:
  c =  1:  12.68
  c =  4:  10.18
  c = 16:   9.84
  c = 63:   7.77
order-4 n-gram on the same text: 5.22 per character, 10559.5 per word (5,348 words, 5.6 characters per word)
```

More context gives lower perplexity, as in Step 1 but now for a neural model: it falls from 12.7 with one character of history to 7.8 with sixty-three. The word-level figure is the character-level model's score expressed per word: a number near 5 per character is a number in the thousands per word, so a perplexity is only comparable between models that cut the text into the same units.

**It flags memorised and garbage documents.** A model assigns high probability to text it has seen many times and very low probability to text unlike anything it has seen. Score 64-character documents of four kinds and compare.

```python
rng = random.Random(0)
kinds = {"planted (memorised)": secrets,
         "other training text": split_documents(train)[100:110],
         "held-out text": split_documents(val)[:20],
         "random characters": [gibberish(64, tok_ppl.chars and "".join(tok_ppl.chars), rng) for _ in range(5)]}
for name, docs in kinds.items():
    p = sorted(doc_perplexity(base_gpt, tok_ppl, d) for d in docs)
    print(f"{name:<22} perplexity min {p[0]:8.1f}   median {p[len(p) // 2]:8.1f}   max {p[-1]:8.1f}")
```

```text
planted (memorised)    perplexity min      2.1   median      2.2   max      2.4
other training text    perplexity min      5.0   median      7.1   max      9.1
held-out text          perplexity min      6.3   median     10.2   max     16.0
random characters      perplexity min   1148.1   median   1477.8   max   2945.8
```

The ranges separate cleanly. The planted passages sit near 2, far below ordinary training text (about 7) and held-out text (about 10), and random characters are in the thousands, because the model is confident about English and a random string is a sequence of surprises. Per-document perplexity is therefore a cheap filter for two jobs: dropping gibberish from a training set, and flagging documents a model has memorised, which is the basis of the contamination checks of Step 6 and of the extraction tests in [16.3](../../16-safety-ethics-law/03-privacy-and-federated-learning/README.md). Its limit is that it needs the model's probabilities, which most hosted APIs do not return for the prompt.

**It does not measure post-training quality.** Instruction tuning moves a model from "predict raw text" to "answer the question", and perplexity on raw text is the wrong ruler for that move. Fine-tune a copy of the model for 120 steps on instruction-formatted examples (the task, input and output template of [12.12](../12-instruction-tuning/README.md)) and score it on the same held-out text.

```python
import copy
sft_gpt = copy.deepcopy(base_gpt)
train_gpt(sft_gpt, torch.tensor(tok_ppl.encode(instruction_text(600))), steps=120, lr=1e-3, warmup=10)
sft_gpt.eval()
held = split_documents(val)[:100]
for name, m in [("base model", base_gpt), ("after instruction tuning", sft_gpt)]:
    geo = math.exp(sum(math.log(doc_perplexity(m, tok_ppl, d)) for d in held) / len(held))
    print(f"{name:<26} held-out raw-text perplexity {geo:7.1f}")
```

```text
base model                 held-out raw-text perplexity     9.9
after instruction tuning   held-out raw-text perplexity   149.0
```

The tuned model scores far worse on Shakespeare, because 120 steps on a narrow format pulled it away from the text it was pretrained on. A well-tuned chat model is not as extreme, but the direction is general: post-training trades some raw-text fit for following instructions, and a higher perplexity there does not mean it is a worse assistant. Perplexity is a good measure for pretraining and for comparing models of the same family on the same text; it is a poor measure of usefulness after post-training, where task accuracy, judges and human preference take over (Steps 2 to 9).

### Step 11: edit distance, and how lexical metrics relate to quality

Step 7 showed that overlap metrics reward copying. A third family measures *fuzzy equality* by edit distance: the number of insertions, deletions and substitutions needed to turn one string into the other, which the dynamic programme of [1.9](../../01-cs-foundations/09-dynamic-programming/README.md) computes. Dividing by the longer length gives a similarity between 0 and 1. It rescues near-miss answers that exact match rejects ("elefant" for "elephant"), at the price of accepting wrong answers that look alike ("7,000" for "70,000"). [`src/lexical_vs_quality.py`](src/lexical_vs_quality.py) uses that function and builds candidates from the toy language of Step 7 with a *known* meaning quality: each content word of a reference sentence is kept, replaced by its synonym (meaning survives) or replaced by a word from another topic (meaning lost), and quality is the share of content words whose meaning survived. For each reference we make 8 candidates with random edit rates and compute the Spearman rank correlation between each metric and the quality, averaged over 60 references.

```python
from lexical_vs_quality import edit_similarity, fuzzy_match, rank_correlations

print("elefant vs elephant:", edit_similarity("elefant", "elephant"), " fuzzy match at 0.7:", fuzzy_match("elefant", "elephant", 0.7))
print("70,000 vs 7,000:    ", round(edit_similarity("70,000", "7,000"), 3), " fuzzy match at 0.8:", fuzzy_match("7,000", "70,000", 0.8))
print("\nSpearman correlation with meaning quality (mean over 60 references):")
for name, rho in rank_correlations().items():
    print(f"  {name:<22}{rho:6.3f}")
```

```text
elefant vs elephant: 0.75  fuzzy match at 0.7: True
70,000 vs 7,000:     0.833  fuzzy match at 0.8: True

Spearman correlation with meaning quality (mean over 60 references):
  BLEU (smoothed)        0.406
  ROUGE-1 F              0.396
  ROUGE-L F              0.396
  word edit similarity   0.396
  char edit similarity   0.261
```

Every lexical metric lands between 0.26 and 0.41, far from 1. They fail for the same reason: a synonym and a wrong word both look like a mismatch, so the metrics cannot tell a paraphrase that keeps the meaning from a replacement that destroys it. ROUGE-1, ROUGE-L and the word-level edit similarity are identical here because the edits never reorder or change the length of the sentence; they would differ on real text. The character-level similarity is lowest, since it also penalises words that merely differ in spelling. The conclusion is the one of Step 7 with a number on it: use lexical metrics as regression tests on tasks with narrow valid outputs, such as extraction and normalisation, and not as a proxy for quality on open-ended text.

A last point about benchmarks themselves. Public benchmarks are retired quickly. When the best models score near the ceiling, differences between them shrink to noise (Step 4 gives the size of the noise), so the benchmark no longer separates models, and harder successors are written. Contamination (Step 6) shortens a benchmark's life further. The practical rule is to expect any public benchmark to saturate within a few years of release, to prefer tests that are refreshed or kept private, and to keep a task-specific set of your own.

### Step 12: the limits of comparative evaluation

Pairwise comparison is attractive because people find "which is better?" easier than "give a score". It has three limits, each visible in a short simulation ([`src/comparative_limits.py`](src/comparative_limits.py)).

**It scales badly.** Comparing every model with every other once needs n(n − 1)/2 pairs: 4,950 for 100 models, each needing many votes. In practice you sample pairs, and the sampling rule matters. With eight models of skills 0 to 2 we count how well the Bradley-Terry ranking matches the truth after a fixed budget of comparisons, with random pairs against pairs chosen among the closest-rated models (after a random warm-up).

```python
import numpy as np
from comparative_limits import (acceptance_rate, bt_mm, bt_win_prob, cycle_win_matrix, pairs_needed,
                                ranking_quality, win_rate_vs_baseline)

print("pairs for 8, 20, 100 models:", [pairs_needed(n) for n in (8, 20, 100)])
skills8 = np.linspace(0, 2, 8)
print(f"{'comparisons':>12}  Kendall tau with the true order (mean of 30 runs)")
print(f"{'':>12}  {'random pairs':>12} {'close pairs':>12}")
for budget in (50, 100, 200, 400):
    r = np.mean([ranking_quality(skills8, "random", budget, s) for s in range(30)])
    c = np.mean([ranking_quality(skills8, "close", budget, s) for s in range(30)])
    print(f"{budget:>12}  {r:12.3f} {c:12.3f}")
```

```text
pairs for 8, 20, 100 models: [28, 190, 4950]
 comparisons  Kendall tau with the true order (mean of 30 runs)
              random pairs  close pairs
          50         0.636        0.652
         100         0.712        0.760
         200         0.836        0.857
         400         0.914        0.921
```

Close pairs help a little at every budget, because they spend votes on the pairs whose order is still uncertain, but the gain is modest and the number of votes needed still grows quickly with the number of models.

**It cannot represent cycles.** A rating gives each model one number, so "A beats B" and "B beats C" force "A beats C". Real preferences can be intransitive: one model good at brevity, another at detail, a third at tone. Simulate three models in a cycle, each beating the next 80% of the time, and fit Bradley-Terry.

```python
wins = cycle_win_matrix(0.8, 400)
scores = bt_mm(wins)
for (i, j), name in zip([(0, 1), (1, 2), (2, 0)], ["A vs B", "B vs C", "C vs A"]):
    emp = wins[i, j] / (wins[i, j] + wins[j, i])
    print(f"{name}: observed win rate {emp:.2f}   Bradley-Terry predicts {bt_win_prob(scores, i, j):.2f}")
```

```text
A vs B: observed win rate 0.81   Bradley-Terry predicts 0.51
B vs C: observed win rate 0.80   Bradley-Terry predicts 0.50
C vs A: observed win rate 0.78   Bradley-Terry predicts 0.48
```

The observed rates are around 0.8 and the fitted scores are nearly equal, so the model predicts coin flips for every pair: a single scale cannot say anything true about a cycle, and whichever strict order a leaderboard prints misstates at least one pair.

**It says nothing about absolute quality.** A win rate is relative to the opponent. Model quality here is a score drawn from a normal distribution with standard deviation 1 around a mean, an answer counts as acceptable if its score reaches a bar of 2, and the baseline has mean 0.

```python
for mu in (1.0, 2.0):
    print(f"mean quality {mu}: wins {win_rate_vs_baseline(mu, 0.0):.0%} of comparisons against the weak baseline, "
          f"but only {acceptance_rate(mu, 2.0):.0%} of its answers meet the bar")
```

```text
mean quality 1.0: wins 76% of comparisons against the weak baseline, but only 16% of its answers meet the bar
mean quality 2.0: wins 92% of comparisons against the weak baseline, but only 50% of its answers meet the bar
```

A model that wins three comparisons out of four against the weak baseline still produces acceptable answers only 16% of the time. Pairwise results answer "which is better", never "is it good enough", so a launch decision needs an absolute check (a rubric, a pass rate on tests or a human audit) alongside the leaderboard. Standardisation is a related problem: different arenas have different voters and prompts, so ratings from different sources are not on one scale.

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

The overlap metrics are one line each in the standard packages, which download nothing for BLEU and ROUGE but need a model download for BERTScore, so the block below does not run in the book:

```python
# no-run
import sacrebleu
from rouge_score import rouge_scorer
from bert_score import score as bert_score

print(sacrebleu.sentence_bleu("the cat sat on the mat", ["the cat is on the mat"]).score)   # 0 to 100, with its own smoothing
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"])
print(scorer.score("the cat is on the mat", "the cat sat on the mat"))                     # (reference, prediction)
P, R, F1 = bert_score(["the cat sat on the mat"], ["the cat is on the mat"], lang="en")    # downloads a pretrained encoder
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
- Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). BLEU: a method for automatic evaluation of machine translation. *ACL 2002*. https://aclanthology.org/P02-1040/
- Lin, C.-Y. (2004). ROUGE: a package for automatic evaluation of summaries. *Text Summarization Branches Out*. https://aclanthology.org/W04-1013/
- Zhang, T., Kishore, V., Wu, F., Weinberger, K. Q., Artzi, Y. (2020). BERTScore: evaluating text generation with BERT. *ICLR 2020*. https://arxiv.org/abs/1904.09675
- Hendrycks, D., et al. (2021). Measuring massive multitask language understanding. *ICLR 2021*. https://arxiv.org/abs/2009.03300
- Chiang, W.-L., et al. (2024). Chatbot Arena: an open platform for evaluating LLMs by human preference. *ICML 2024*. https://arxiv.org/abs/2403.04132
- Huyen, C. (2025). *AI Engineering*. O'Reilly. (Chapters on evaluation methodology.)
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 3 (perplexity interpretation and use cases, lexical similarity, limits of comparative evaluation).
- Carlini, N., Tramer, F., Wallace, E., et al. (2021). Extracting training data from large language models. *USENIX Security 2021*. https://arxiv.org/abs/2012.07805 (low-perplexity documents as memorisation signals).
