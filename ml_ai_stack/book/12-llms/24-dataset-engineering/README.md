# 12.24 Dataset engineering for fine-tuning

> Track: **Core** · Time: ~100 min · Prerequisites: [12.12 Instruction tuning](../12-instruction-tuning/README.md), [12.19 Evaluating LLMs](../19-evaluating-llms/README.md), [5.9 Data quality and labeling](../../05-data-science/09-data-quality-and-labeling/README.md), [13.12 Guardrails](../../13-llm-and-agent-engineering/12-guardrails/README.md)
>
> You will be able to: audit an instruction dataset for planted defects, find near-duplicates with MinHash and locality-sensitive hashing, clean and filter text, grow a dataset by synthesis (Self-Instruct, Evol-style rewriting, back-translation) and verify it, show why training on model output alone degrades a model, estimate how much data a task needs from a learning curve, and measure annotator agreement.

**Origin.** Fine-tuning data moved from "as much as possible" to "carefully chosen" when [Zhou et al. 2023](#references) (LIMA) reached strong results with 1,000 curated examples. Near-duplicate detection by MinHash comes from [Broder 1997](#references) and is used to clean web corpora for language models ([Lee et al. 2022](#references)). Synthetic instructions come from Self-Instruct ([Wang et al. 2023](#references)) and its rewriting variant Evol-Instruct ([Xu et al. 2023](#references)); instruction back-translation is from [Li et al. 2024](#references). The collapse of models trained on their own output was described by [Shumailov et al. 2024](#references), and the limits of imitating a stronger model by [Gudibande et al. 2023](#references).

## Why this matters

Almost every fine-tuning failure that is not a bug is a data problem: a duplicated set of examples that quietly inflates the score, a special token pasted into the answers, one annotator who misreads the guidelines, a test set that leaked into training. Models, methods and libraries are shared by everyone; your data is the one part of the pipeline that is yours. A team that can inspect, clean, extend and measure its data improves faster than one that tries another model.

## Intuition

A **data-centric** view holds the model and training code fixed and improves the data; a model-centric view holds the data fixed and improves the model. Both matter, but the second is crowded and the first is cheap to start. Dataset engineering is a pipeline with a feedback loop:

| stage | question | what you do |
| --- | --- | --- |
| curate | what examples teach the behaviour I want? | pick sources and formats, set quality criteria, check coverage |
| acquire | where do they come from? | existing data, human annotation, application logs, synthesis |
| process | is it clean? | inspect, deduplicate, filter, remove personal data |
| evaluate | is it enough and is it right? | learning curves, verification, agreement between annotators |

**What data for which stage.** Supervised fine-tuning needs (instruction, response) pairs, either one turn or several. Preference tuning needs (prompt, chosen, rejected) triples ([12.15](../15-dpo-and-preference-optimization/README.md)). Reasoning models need examples that include the chain of thought ([12.16](../16-reasoning-models/README.md)), and tool-using agents need examples of calls and results ([13.6](../../13-llm-and-agent-engineering/06-tool-use/README.md)). For all of them the examples worth having are **relevant** to your task, **aligned** with the behaviour you want (a response that a user would accept), **consistent** across annotators and across similar prompts, **correctly formatted**, **unique** (not repeated, or the model overweights them), and **compliant** (licensed, free of personal data). The LIMA result is the usual evidence that quality and diversity beat volume for fine-tuning, because fine-tuning mostly teaches a format and a style on top of knowledge that pretraining already provided.

All demonstrations here use the toy task grammar of [12.12](../12-instruction-tuning/README.md) (reverse, uppercase, sort or take the first letter of a short string), because there the right answer is computable and every defect we plant is known. The code is in [`src/`](src/).

## The idea, precisely

**Jaccard similarity** of two sets A and B is |A ∩ B| / |A ∪ B|. Represent a document by the set of its word k-grams (its *shingles*) and the similarity of two documents by the Jaccard of their shingle sets.

**MinHash.** Take a random hash function h on shingles and let m(A) = min over A of h. For a random h, the chance that two sets have the same minimum is exactly their Jaccard similarity: the minimum of A ∪ B is equally likely to be any of its elements, and A and B agree on it exactly when it lies in A ∩ B. Using n independent hash functions gives a *signature* of n minima, and the fraction of positions at which two signatures agree is an unbiased estimate of the Jaccard similarity with standard deviation sqrt(J (1 − J) / n).

**Locality-sensitive hashing (LSH).** Comparing all pairs of signatures is quadratic. Split each signature of n = b · r values into b *bands* of r rows and put each band in a hash table; two documents become a *candidate pair* if they share a bucket in at least one band. If their Jaccard similarity is s, a band matches with probability s^r, so the pair is a candidate with probability

```text
P(candidate) = 1 − (1 − s^r)^b
```

This S-shaped curve switches from near 0 to near 1 around the threshold (1/b)^(1/r). More rows per band means fewer false candidates; more bands means fewer misses. Candidates are then verified, for instance with the signature estimate.

**Types of duplication.** Whole-document duplicates are removed with an exact hash. Cross-document near-duplicates (the same article with a changed header) need MinHash. Intra-document duplication is a document that repeats a passage inside itself, found by counting repeated n-grams within the text.

**Power-law fit of a learning curve.** When a score such as the error or the loss falls with the number of training examples n roughly as a · n^(−b), then log(error) is a straight line in log n with slope −b. Fit a and b by least squares in log-log space, and ask where the line reaches a target.

**Model collapse.** Fit a distribution to samples, then sample from the fit and fit again, repeatedly. Each fit loses a little: rare events are under-sampled and the estimate of the spread is noisy and, for the maximum-likelihood estimate, biased low (by the factor (n − 1)/n in the variance). The errors compound over generations because the next fit never sees the original data.

## Build it

### Step 1: what a defective dataset looks like

We build 300 instruction rows with a known response (the output of the task function), then plant five kinds of defect, remembering which rows we touched: ten exact duplicates, eight responses with a leaked special token such as `<|im_end|>`, six empty responses, five absurdly long responses, and a "bad" annotator whose answers are wrong 40 percent of the time.

```python
from data_inspection import *

rows, planted = make_raw_set(300, seed=0)
print(rows[0])
print(rows[1])
```

Expected output:

```text
{'id': 0, 'task': 'upper', 'input': 'aehgeh', 'prompt': 'Uppercase this: aehgeh', 'response': 'AEHGEH', 'source': 'synthetic', 'annotator': 'ann_a'}
{'id': 1, 'task': 'reverse', 'input': 'cbece', 'prompt': 'Reverse the string cbece.', 'response': 'ecebc <s>', 'source': 'synthetic', 'annotator': 'ann_a'}
```

Row 1 already carries a leaked `<s>` token, and a model trained on it would learn to emit it. Nothing in the loss would tell you.

### Step 2: inspect before you train

Count lengths, look for special tokens, empty answers, outliers and exact duplicates, and verify answers where an answer can be checked. Compare what the checks find with what we planted.

```python
lengths = [len(r["response"]) for r in rows]
edges = [0, 1, 5, 9, 20, 100]
print("response length (characters) histogram, bin starts", edges, "->", length_histogram(lengths, edges))
found = find_problems(rows)
for kind in planted:
    print(f"{kind:10s} planted {len(planted[kind]):3d}  found {len(found[kind]):3d}  identical sets: {found[kind] == planted[kind]}")
rates = error_rate_by(rows, "annotator", found["wrong"])
print("share of wrong answers per annotator:", {k: round(v, 2) for k, v in rates.items()})
print("share of rows per source:", {k: round(sum(r['source'] == k for r in rows) / len(rows), 2) for k in SOURCES})
```

Expected output:

```text
response length (characters) histogram, bin starts [0, 1, 5, 9, 20, 100] -> [3, 140, 148, 4, 1, 4]
duplicate  planted  10  found  10  identical sets: True
leak       planted   8  found   8  identical sets: True
empty      planted   6  found   6  identical sets: True
long       planted   5  found   5  identical sets: True
wrong      planted  48  found  48  identical sets: True
share of wrong answers per annotator: {'ann_a': 0.0, 'ann_b': 0.0, 'ann_c': 0.48}
share of rows per source: {'forum': 0.29, 'docs': 0.37, 'synthetic': 0.34}
```

Every planted defect is found, and the per-annotator table points straight at the third annotator, which a global accuracy number would have hidden. In real data the "wrong" check is the hard one: it needs a verifier (step 6) or a human. The other four are mechanical and cost nothing, so run them on every dataset, every time. Note what a length histogram shows even without any labels: a small bar at zero (the empty answers) and a few at the far right (the absurdly long responses).

### Step 3: deduplicate with MinHash and LSH

Duplicates inflate the weight of some examples, and near-duplicates between training and test sets inflate scores ([12.19](../19-evaluating-llms/README.md)). The corpus has 120 random documents of 70 words plus 15 near-copies in which 4 percent of the words were replaced. First, how good is the MinHash estimate of the Jaccard similarity?

```python
from minhash_lsh import *

docs, planted_pairs = make_corpus()
hasher = MinHasher(n_hashes=128)
sets = {i: shingles(t) for i, t in docs.items()}
sigs = {i: hasher.signature(s) for i, s in sets.items()}
print("pair        exact  estimate  binomial std")
for a, b in sorted(planted_pairs)[:6]:
    j = jaccard(sets[a], sets[b])
    print(f"{a:3d},{b:3d}   {j:.3f}   {estimate_jaccard(sigs[a], sigs[b]):.3f}     {(j * (1 - j) / 128) ** 0.5:.3f}")
```

Expected output:

```text
pair        exact  estimate  binomial std
 22,134   0.679   0.711     0.041
 27,129   0.863   0.859     0.030
 45,133   0.766   0.719     0.037
 47,126   0.766   0.727     0.037
 50,132   0.581   0.570     0.044
 67,125   0.766   0.727     0.037
```

The estimates scatter around the exact value by about one binomial standard deviation. Now choose the band structure. With 128 values per signature, we can use 32 bands of 4 rows, 16 of 8 or 8 of 16:

```python
sims = (0.3, 0.5, 0.7, 0.8, 0.9)
print("bands x rows   threshold   P(candidate) at similarity", sims)
for b, r in ((32, 4), (16, 8), (8, 16)):
    print(f"{b:5d} x {r:2d}     {lsh_threshold(b, r):.3f}      ", [round(lsh_match_probability(s, b, r), 3) for s in sims])
cands = lsh_candidates(sigs, 32, 4)
print(f"candidate pairs from LSH: {len(cands)} of {len(docs) * (len(docs) - 1) // 2:,} possible; planted pairs among them: {len(cands & planted_pairs)} of {len(planted_pairs)}")
kept, removed = dedup(docs)
print(f"after dedup: {len(docs)} -> {len(kept)} documents; removed exactly the planted copies: {({(a, b) for a, b, _ in removed} == planted_pairs)}")
print("repeated trigrams inside one document:", round(intra_document_repeat('the cat sat on the mat the cat sat on the mat'), 2))
```

Expected output:

```text
bands x rows   threshold   P(candidate) at similarity (0.3, 0.5, 0.7, 0.8, 0.9)
   32 x  4     0.420       [0.229, 0.873, 1.0, 1.0, 1.0]
   16 x  8     0.707       [0.001, 0.061, 0.613, 0.947, 1.0]
    8 x 16     0.878       [0.0, 0.0, 0.026, 0.204, 0.806]
candidate pairs from LSH: 15 of 9,045 possible; planted pairs among them: 15 of 15
after dedup: 135 -> 120 documents; removed exactly the planted copies: True
repeated trigrams inside one document: 0.4
```

The 32 x 4 setting has a threshold of about 0.42, so a pair at 0.7 or more is a candidate almost surely, and a pair at 0.3 is a candidate in about a quarter of cases (those are removed by the verification threshold). The 8 x 16 setting is much stricter: it would miss most of our near-copies, whose similarity is 0.6 to 0.9. Pick bands and rows from the similarity you want to catch, and verify the candidates. LSH turned 9,045 possible comparisons into 15 candidate pairs here; on a web-scale corpus the saving is the difference between feasible and not.

### Step 4: clean and filter

Text scraped from the web is wrapped in HTML and Markdown that you do not want the model to imitate, contains personal data, and includes junk that no filter on length alone removes.

```python
from finetune_data_cleaning import *

raw = "<div class='x'>Reset the router &amp; wait.</div>\n## Steps\n- **Unplug** it, see [the docs](http://example.com)"
print(strip_markup(raw))
print(mask_pii("Contact bob@example.com or 555-123-4567 about card 4111 1111 1111 1111."))
texts = make_mixed_texts(200, seed=0)
cleaned = [(strip_markup(t), good) for t, good in texts]
kept = [(t, g) for t, g in cleaned if passes_filter(t)]
print(f"{len(texts)} texts, {sum(g for _, g in texts)} good; the filter keeps {len(kept)}, of which good: {sum(g for _, g in kept)}")
print("signals of a junk text:", {k: round(v, 2) for k, v in quality_signals('buy cheap watches online ' * 4).items()})
scores = [quality_signals(t)["words"] for t, _ in cleaned]
top = select_top([t for t, _ in cleaned], scores, 0.25)
print("a quarter of the data chosen by length alone:", len(top), "texts; mean words", round(sum(len(t.split()) for t in top) / len(top), 1))
```

Expected output:

```text
Reset the router & wait. Steps Unplug it, see the docs
('Contact [EMAIL_1] or [PHONE_1] about card [CARD_1].', {'[EMAIL_1]': 'bob@example.com', '[CARD_1]': '4111 1111 1111 1111', '[PHONE_1]': '555-123-4567'})
200 texts, 142 good; the filter keeps 142, of which good: 142
signals of a junk text: {'words': 16.0, 'alpha_share': 0.84, 'top_word_share': 0.25, 'longest_run': 1.0, 'repeat_share': 0.71}
a quarter of the data chosen by length alone: 50 texts; mean words 13.9
```

The filter keeps all 142 good texts and none of the 58 junk ones, because the repeated-trigram signal catches the keyword spam that a word-frequency cap alone misses (the junk text above has a top-word share of exactly 0.25). The masking function is the one from the guardrails chapter ([13.12](../../13-llm-and-agent-engineering/12-guardrails/README.md)). It also catches the card number, and only because the number passes the Luhn checksum. Selecting by a score is the idea behind "less is more": rank by a quality signal and keep the top. A signal as crude as word count selects for length, which is not quality, so always check what a score actually rewards before trusting it.

### Step 5: synthesise data

When you have too little data, you can write more with rules or with a model. Four techniques follow.

**Counterfactual swaps.** Data often carries a skew. Here, doctors and engineers are "he" nine times in ten, nurses and teachers "she". Swapping the gendered words of every sentence and adding the copies balances the data without inventing new facts.

```python
from data_synthesis import *

ss = skewed_sentences(400)
bal = ss + [counterfactual_swap(s) for s in ss]
print(ss[0], "->", counterfactual_swap(ss[0]))
print("share of 'he' per profession before:", [round(pronoun_share(ss, p), 2) for p in PROFESSIONS], PROFESSIONS)
print("share of 'he' per profession after: ", [round(pronoun_share(bal, p), 2) for p in PROFESSIONS])
```

Expected output:

```text
The teacher said that she would bring her notes. -> The teacher said that he would bring his notes.
share of 'he' per profession before: [0.91, 0.07, 0.94, 0.11] ['doctor', 'nurse', 'engineer', 'teacher']
share of 'he' per profession after:  [0.5, 0.5, 0.5, 0.5]
```

**Self-Instruct.** A teacher model is shown a few instructions from a pool and proposes a new one; a filter rejects it when it is too similar to an existing pool member (ROUGE-L from [12.19](../19-evaluating-llms/README.md)). Our stand-in teacher copies and lightly rewords a seed half of the time, which is the common failure of real teachers.

```python
seeds = ["Please reverse the string I give you.", "Sort alphabetically the text below.", "Uppercase this word.",
         "Return the initial character of the following letters."]
for use_filter in (True, False):
    pool, stats = self_instruct(seeds, 200, ToyTeacher(seed=1), threshold=0.7, use_filter=use_filter)
    print(f"filter {str(use_filter):5s}: pool {len(pool):3d}, rejected {stats['rejected']:3d} of {stats['proposed']}, "
          f"diversity {pool_diversity(pool):.3f}, tasks covered {len({instruction_task(p) for p in pool})}")
pool, _ = self_instruct(seeds, 200, ToyTeacher(seed=1))
print(pool[4:7])
teacher = ToyTeacher(seed=3)
print([teacher.answer(p, "dcba") for p in pool[:6]])
```

Expected output:

```text
filter True : pool  34, rejected 170 of 200, diversity 0.374, tasks covered 4
filter False: pool 204, rejected   0 of 200, diversity 0.054, tasks covered 5
['Please uppercase the following letters.', 'I need you to write backwards the text below.', 'Shout the text below.']
['abcd', 'abcd', 'DCBA', 'd', 'DCBA', 'd']
```

Without the filter the pool fills up with near-copies (200 proposals become 204 members with a diversity of 0.05); with it, most proposals are rejected and what remains is varied (diversity 0.37). The last line shows the second half of the pipeline: the teacher also writes the answers, and it does so imperfectly. The sixth answer should be `abcd` (the instruction asks to write `dcba` backwards) and the teacher wrote `d`, which is why step 6 exists. The count of five tasks without the filter includes instructions whose verb a careless rewording removed, which no longer ask for anything.

**Evol-style rewriting.** Instead of asking a teacher for brand-new instructions, rewrite existing ones to be harder with operators: add a constraint, chain another step, make the input longer. Because our grammar is executable, every rewritten instruction has a known answer.

```python
rng = random.Random(0)
for spec in evolve(Spec(("reverse",), "abcd"), 3, rng):
    print(spec.complexity(), spec.render(), "->", spec.answer())
```

Expected output:

```text
2 Reverse 'abcd'. -> dcba
3 Reverse and then uppercase 'abcd'. -> DCBA
4 Reverse and then uppercase 'abcd', and keep only the first 2 characters of the result. -> DC
4 Reverse and then uppercase 'abcdgeh', and keep only the first 2 characters of the result. -> HE
```

**Instruction back-translation.** Often you have plenty of good *outputs* (articles, answers, code) and no instructions. Ask a model what instruction would produce each output, score each guess, and keep only the confident ones. We guess among three random tasks with a noisy score:

```python
from sft import TASKS, make_dataset

rng = random.Random(0)
data = make_dataset(400, 5)
first_right = kept = kept_right = 0
for ex in data:
    best, score, first = backtranslate(ex.input, ex.output, rng, noise=0.7)
    first_right += TASKS[first](ex.input) == ex.output
    if score >= 4.0:
        kept += 1
        kept_right += TASKS[best](ex.input) == ex.output
print(f"first guess right {first_right / len(data):.3f}; best-scored guess kept for {kept / len(data):.1%} of the data, right {kept_right / kept:.3f}")
```

Expected output:

```text
first guess right 0.297; best-scored guess kept for 62.7% of the data, right 0.936
```

Scoring and thresholding lift the quality of the retained data from 30 percent right (the first guess) to 94 percent, at the price of keeping 63 percent of the outputs. This is the trade at the heart of synthetic data: generate more than you need, then verify and keep the part you trust.

### Step 6: verify

Two kinds of check apply to generated data. A **functional check** executes or computes the answer: here we call the task function, for code you would run unit tests, for arithmetic you would recompute. A **judge** is a model that scores the answer and a threshold keeps the good ones. Judges are cheap and general but noisy. With a judge whose scores overlap between right and wrong answers, how much does it agree with execution?

```python
truth = [True] * 140 + [False] * 60          # 70 percent of generated answers are right
for noise in (0.1, 0.2, 0.5):
    r = agreement_with_execution(truth, FakeJudge(noise=noise, seed=1))
    print(f"judge noise {noise}: keeps {r['kept']:.2f}, precision {r['precision']:.3f}, recall {r['recall']:.3f}, kappa with execution {r['kappa']:.3f}")
```

Expected output:

```text
judge noise 0.1: keeps 0.72, precision 0.958, recall 0.986, kappa with execution 0.903
judge noise 0.2: keeps 0.69, precision 0.848, recall 0.836, kappa with execution 0.481
judge noise 0.5: keeps 0.61, precision 0.780, recall 0.686, kappa with execution 0.218
```

A noisier judge keeps wrong answers (precision falls) and loses right ones (recall falls). Use execution wherever it exists, a judge where it does not, and measure the judge's agreement with a verified sample, as in [12.19](../19-evaluating-llms/README.md).

### Step 7: model collapse

What if the data we generate is used to train the next model, whose output trains the next, and so on? First a Gaussian. Each generation fits a mean and a standard deviation to 10 samples drawn from the previous generation's fit, 10 generations in all, averaged over 400 independent chains; the original has standard deviation 1.

```python
from model_collapse import *

print("generation:                      ", list(range(0, 11, 2)))
for f in (0.0, 0.2, 0.5):
    r = gaussian_generations(n=10, gens=10, real_fraction=f, runs=400)
    print(f"real share {f:.1f}: mean fitted std  ", [round(float(x), 2) for x in r["std"][::2]])
    print(f"              chains with std < 0.5", [round(float(x), 2) for x in r["collapsed"][::2]])
```

Expected output:

```text
generation:                       [0, 2, 4, 6, 8, 10]
real share 0.0: mean fitted std   [0.93, 0.76, 0.65, 0.56, 0.47, 0.41]
              chains with std < 0.5 [0.02, 0.2, 0.4, 0.54, 0.66, 0.73]
real share 0.2: mean fitted std   [0.93, 0.84, 0.83, 0.83, 0.82, 0.83]
              chains with std < 0.5 [0.02, 0.08, 0.08, 0.13, 0.12, 0.12]
real share 0.5: mean fitted std   [0.93, 0.89, 0.9, 0.9, 0.89, 0.91]
              chains with std < 0.5 [0.02, 0.02, 0.02, 0.03, 0.04, 0.04]
```

Starting from 0.93 (the average of a biased estimate on 10 samples), the spread falls to 0.41 after ten generations, and 73 percent of the chains have lost more than half of it: the tails go first, because rare values are rarely sampled and each fit remembers only what was sampled. With 20 percent fresh real data mixed into every generation, the spread stabilises near 0.83, and with 50 percent it stays near 0.9. Collapse is a statistical effect, not a software bug, and fresh real data is the cure.

The same happens to a character-level model. We fit a trigram model to 20,000 characters of Shakespeare, sample the same amount of text from it, refit on the sample, and repeat, counting the distinct character trigrams that survive:

```python
text = open("../01-language-modeling/data/tinyshakespeare.txt", encoding="utf-8").read()[:20000]
print("generation:                    ", list(range(0, 9, 2)))
for f in (0.0, 0.1, 0.3):
    h = ngram_generations(text, gens=8, real_fraction=f)
    print(f"real share {f:.1f}: distinct trigrams", [x["distinct"] for x in h[::2]], " entropy (bits)", [round(x["entropy"], 2) for x in h[::2]])
```

Expected output:

```text
generation:                     [0, 2, 4, 6, 8]
real share 0.0: distinct trigrams [3509, 2535, 2079, 1812, 1598]  entropy (bits) [10.58, 10.27, 10.1, 9.95, 9.81]
real share 0.1: distinct trigrams [3509, 2648, 2391, 2254, 2264]  entropy (bits) [10.58, 10.33, 10.21, 10.15, 10.11]
real share 0.3: distinct trigrams [3509, 2865, 2852, 2814, 2779]  entropy (bits) [10.58, 10.39, 10.38, 10.39, 10.37]
```

Distinct trigrams drop from 3,509 to about 1,600 in eight generations with no fresh text, and the entropy of the text falls with them: the rare character sequences vanish. Mixing in 30 percent of the original text keeps about 80 percent of them.

Three more points belong with collapse. **Superficial imitation**: a smaller model trained on a stronger model's answers can learn the style, confident and well formatted, without the knowledge, and then looks better to a casual reader than it is ([Gudibande et al. 2023](#references)); evaluate on facts and tasks, not on tone. **Opaque lineage**: once data is mixed from many sources and models, you may no longer know where an example came from, whether its licence allows training, or which model wrote it; keep a record of source, licence, generator and date for every example. **Contamination**: synthetic data made by a model that saw your benchmark can carry the benchmark into your training set ([12.19](../19-evaluating-llms/README.md)).

### Step 8: how much data is enough

We fine-tune the character GPT of [12.12](../12-instruction-tuning/README.md) on the first 25, 50, 100, 200 and 400 training examples with a fixed number of updates, and score the loss on the response tokens and the exact-match rate on 100 held-out examples. This takes about 40 seconds.

```python
import torch

from data_scaling import *
from sft import TASKS, make_splits

torch.set_num_threads(1)               # a fixed thread count makes the training results reproducible

train, test = make_splits(2000, 200, 0)
test = test[:100]
rows_lc = learning_curve(train, test, [25, 50, 100, 200, 400], steps=300)
for r in rows_lc:
    print(f"{r['n']:4d} examples: test loss {r['loss']:.3f}, exact match {r['exact_match']:.3f}")
ns = [r["n"] for r in rows_lc]
for k in (3, 5):
    a, b = fit_power_law(ns[:k], [r["loss"] for r in rows_lc[:k]])
    print(f"fit on the first {k} sizes: loss = {a:.1f} * n^-{b:.2f}; predicts {predict_power_law(a, b, 400):.3f} at n = 400 (measured {rows_lc[-1]['loss']:.3f})")
```

Expected output:

```text
  25 examples: test loss 5.058, exact match 0.029
  50 examples: test loss 4.417, exact match 0.083
 100 examples: test loss 2.807, exact match 0.194
 200 examples: test loss 1.652, exact match 0.303
 400 examples: test loss 0.468, exact match 0.616
fit on the first 3 sizes: loss = 20.9 * n^-0.42; predicts 1.642 at n = 400 (measured 0.468)
fit on the first 5 sizes: loss = 98.7 * n^-0.83; predicts 0.689 at n = 400 (measured 0.468)
```

The loss falls steadily, but a power law fitted on the three small sizes badly misjudges the curve: it predicts a loss of 1.6 at 400 examples, when the model reaches 0.47. The curve is steeper at the end than at the start, probably because the model first has to learn the format (the loss at 25 examples is worse than a uniform guess, a sign of overfitting) and only then the tasks. The lesson is about method: a learning curve is a diagnostic, and extrapolating it is safe only from points near the size you care about. The honest use is to ask whether the last doubling still paid off (here it did: the loss dropped by 72 percent and the exact match doubled), and to run one more point before committing to a large annotation budget.

**Coverage.** With a fixed budget of 200 examples, is it better to spread them over all four tasks or to concentrate them on two?

```python
test_all = make_splits(2000, 200, 0)[1][:100]
for name, tasks in (("spread over four tasks", list(TASKS)), ("concentrated on reverse and upper", ["reverse", "upper"])):
    model = fine_tune(task_mix(200, tasks), steps=300)
    per = exact_match_by_task(model, TOK, test_all)
    print(f"{name:34s}", {k: round(v, 2) for k, v in per.items()})
```

Expected output:

```text
spread over four tasks             {'first': 0.96, 'reverse': 0.19, 'sort': 0.1, 'upper': 0.0}
concentrated on reverse and upper  {'first': 0.0, 'reverse': 0.42, 'sort': 0.0, 'upper': 0.43}
```

Concentrating the budget raises reverse from 0.19 to 0.42 and upper from 0.0 to 0.43, and drops first from 0.96 and sort from 0.10 to zero: a model learns what the data covers and, at this scale, does not transfer the rest. Decide the coverage you need first, then spread the examples to match, and check every task slice separately, not only the average.

### Step 9: annotation, and logs as a source of data

Human annotators write or label data and disagree. For a binary quality label we simulate three annotators who are right 95, 90 and 70 percent of the time on clear items and guess on *ambiguous* items, the ones the guidelines do not settle. Cohen's kappa ([5.9](../../05-data-science/09-data-quality-and-labeling/README.md)) measures their agreement beyond chance.

```python
from annotation_flywheel import *

rng = random.Random(0)
truth = [rng.randint(0, 1) for _ in range(400)]
for name, amb in (("vague guidelines (30% ambiguous)", 0.3), ("clear guidelines (5% ambiguous)", 0.05)):
    labels, _ = simulate_labels(truth, [0.95, 0.9, 0.7], amb)
    k = pairwise_kappa(labels)
    print(f"{name}: kappa A-B {k[(0, 1)]:.2f}, A-C {k[(0, 2)]:.2f}, B-C {k[(1, 2)]:.2f}; accuracy of each {[round(accuracy_against(truth, l), 2) for l in labels]}, "
          f"majority vote {accuracy_against(truth, majority_vote(labels)):.3f}")
```

Expected output:

```text
vague guidelines (30% ambiguous): kappa A-B 0.53, A-C 0.35, B-C 0.28; accuracy of each [0.86, 0.78, 0.67], majority vote 0.838
clear guidelines (5% ambiguous): kappa A-B 0.67, A-C 0.37, B-C 0.34; accuracy of each [0.93, 0.88, 0.72], majority vote 0.950
```

Two effects are visible. Clearer guidelines raise the agreement and the accuracy, since fewer items are left to chance; writing guidelines for open-ended outputs means writing down examples of the boundary cases, such as what counts as "too long" or "off topic", until two people agree. With clear guidelines a majority of three (0.950) beats the best individual annotator (0.93); with vague ones it does not (0.838 against 0.86), because a label that was a coin flip stays a coin flip however many people vote. The weakest annotator also lowers the agreement of every pair that includes them: the low kappa on the pairs with annotator C flags who to retrain.

The cheapest source of new data is the application itself: logs. A thumbs-up response is a training example. A response the user edited gives both a training example (the edit) and a preference pair (edit over original). A thumbs-down without an edit is not training data, because it says what is wrong and not what is right, so it goes to review. Personal data is masked before anything is stored. User feedback in products is the subject of [13.19](../../13-llm-and-agent-engineering/19-user-feedback/README.md).

```python
logs = make_logs(200, seed=0)
data = logs_to_data(logs)
print({k: len(v) for k, v in data.items()})
print(data["preference"][0])
print("raw prompts with an email:", sum('@' in l['prompt'] for l in logs), "; after masking:", sum('@' in p for p, _ in data['sft'] + data['review'] + data['skipped']))
records = [{"source": "forum", "license": "cc-by", "generator": "human", "date": "2025-01"}, {"source": "synthetic"}, {"source": "scrape", "date": "2025-02"}]
print("records missing a lineage field:", dict(lineage_gaps(records)))
```

Expected output:

```text
{'sft': 42, 'preference': 13, 'review': 14, 'skipped': 144}
{'prompt': 'Summarise ticket 6', 'chosen': 'better summary 6', 'rejected': 'summary 6'}
raw prompts with an email: 22 ; after masking: 0
records missing a lineage field: {'license': 2, 'generator': 2, 'date': 1}
```

This closes the loop: ship, collect, curate, retrain, evaluate on the same held-out set, and ship again. The flywheel works only if the steps above (inspection, deduplication, verification) run on the new data as well; a feedback loop that feeds on its own unreviewed output is the collapse of step 7 in slow motion.

## Use it

Libraries do the standard pieces. For agreement and curve fitting, scikit-learn and SciPy have the functions we wrote; the exact-Jaccard and MinHash estimate can be checked against a direct computation.

```python
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import cohen_kappa_score

labels, _ = simulate_labels(truth, [0.95, 0.9, 0.7], 0.3)
print("kappa:", round(pairwise_kappa(labels)[(0, 1)], 4), round(cohen_kappa_score(labels[0], labels[1]), 4))
a, b = fit_power_law([10, 20, 40, 80, 160], [3.0 * n ** -0.5 * (1 + 0.05 * (-1) ** n) for n in (10, 20, 40, 80, 160)])
(ca, cb), _ = curve_fit(lambda n, a, b: a * np.power(n, -b), [10, 20, 40, 80, 160], [3.0 * n ** -0.5 * (1 + 0.05 * (-1) ** n) for n in (10, 20, 40, 80, 160)], p0=(1, 0.5))
print("power law, log-log least squares:", round(a, 3), round(b, 3), " nonlinear least squares:", round(float(ca), 3), round(float(cb), 3))
```

Expected output:

```text
kappa: 0.53 0.53
power law, log-log least squares: 3.15 0.5  nonlinear least squares: 3.15 0.5
```

For MinHash at scale use a library such as `datasketch` (classes `MinHash` and `MinHashLSH`); for whole-pipeline cleaning of web text, projects such as `datatrove` provide tested filters and deduplication stages. Both are optional and not installed here, and their interfaces change between versions.

## Common mistakes

- **Training before looking.** Open a hundred random rows, plot the length histogram and count duplicates first. Every defect in step 2 is invisible in the loss.
- **Deduplicating only exact copies.** Near-copies are far more common than exact ones. Use shingles and MinHash, and deduplicate across the train and test split too.
- **Trusting a quality score without checking what it rewards.** A filter by length, perplexity or a judge selects for that property, which may not be quality.
- **Generating synthetic data and keeping all of it.** Generate more than you need, verify, and keep the part that passes. Unverified synthetic data teaches the teacher's mistakes.
- **Training a model on its own output without fresh real data.** Rare cases vanish generation by generation. Keep a stream of real data in every round.
- **Extrapolating a learning curve from small sizes.** The curve changes shape once the format is learned. Add a point near the size you plan to buy.
- **Looking only at the average.** A balanced average can hide a task at zero. Report every slice.
- **Annotating without written guidelines.** Disagreement between annotators sets an upper limit on what any model can learn from the labels.

## Summary

- A dataset has stages (curate, acquire, process, evaluate) and a feedback loop from the product. Good examples are relevant, aligned, consistent, well formatted, unique and compliant; quality beats volume for fine-tuning.
- Inspect first: length histograms, special tokens, empty and outlier answers, exact duplicates and a per-annotator error rate found every defect planted in our data.
- MinHash estimates Jaccard similarity with a standard deviation of sqrt(J(1 − J)/n); LSH with b bands of r rows makes a pair a candidate with probability 1 − (1 − s^r)^b, so 15 candidate pairs replaced 9,045 comparisons.
- Clean markup and personal data, filter with several signals, and know what a quality score rewards.
- Synthesis (templates, counterfactual swaps, Self-Instruct, Evol-style rewriting, back-translation) is only as good as the verification behind it: execution where possible, a calibrated judge elsewhere.
- Training on a model's own output collapses its distribution (spread 0.93 to 0.41 in ten generations); fresh real data stops it. Keep lineage for every example.
- A learning curve says how much data pays off, but extrapolating from small sizes was wrong by a factor of more than three; coverage matters as much as count. Measure annotator agreement with kappa and write guidelines until it is high.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Zhou, C., Liu, P., Xu, P., et al. (2023). LIMA: less is more for alignment. *NeurIPS 2023*. https://arxiv.org/abs/2305.11206
- Broder, A. Z. (1997). On the resemblance and containment of documents. *Compression and Complexity of Sequences 1997*.
- Lee, K., Ippolito, D., Nystrom, A., et al. (2022). Deduplicating training data makes language models better. *ACL 2022*. https://arxiv.org/abs/2107.06499
- Wang, Y., Kordi, Y., Mishra, S., et al. (2023). Self-Instruct: aligning language models with self-generated instructions. *ACL 2023*. https://arxiv.org/abs/2212.10560
- Xu, C., Sun, Q., Zheng, K., et al. (2023). WizardLM: empowering large language models to follow complex instructions. https://arxiv.org/abs/2304.12244
- Li, X., Yu, P., Zhou, C., et al. (2024). Self-alignment with instruction backtranslation. *ICLR 2024*. https://arxiv.org/abs/2308.06259
- Shumailov, I., Shumaylov, Z., Zhao, Y., et al. (2024). AI models collapse when trained on recursively generated data. *Nature* 631, 755-759. https://doi.org/10.1038/s41586-024-07566-y
- Gudibande, A., Wallace, E., Snell, C., et al. (2023). The false promise of imitating proprietary LLMs. https://arxiv.org/abs/2305.15717
- Gekhman, Z., Yona, G., Aharoni, R., et al. (2024). Does fine-tuning LLMs on new knowledge encourage hallucinations? *EMNLP 2024*. https://arxiv.org/abs/2405.05904
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement* 20(1), 37-46.
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 8 (dataset engineering: curation, augmentation and synthesis, processing).
