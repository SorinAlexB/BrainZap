# 13.19 User feedback

> Track: **Deep** · Time: ~70 min · Prerequisites: [12.15 DPO and preference optimization](../../12-llms/15-dpo-and-preference-optimization/README.md), [13.17 Evaluation criteria and model selection](../17-evaluation-criteria-and-model-selection/README.md), [13.18 AI application architecture and observability](../18-ai-application-architecture-and-observability/README.md)
>
> You will be able to: pull implicit signals out of conversations, measure how sparse and biased explicit feedback is, combine weak signals into one quality score, turn behaviour into preference pairs, choose when to ask users for feedback, and recognise leniency, position and length biases in what users say.
>
> Reading order: this chapter can be read before the capstone [13.15](../15-capstone-rag-agent/README.md); it is numbered after it only to keep links stable.

**Origin.** The treatment of conversational feedback as a product signal, the list of implicit signals (early termination, error correction, regeneration, edits, complaints) and the advice to ask at the moment the user is affected follow the user-feedback section of the architecture chapter in [Huyen 2025](#references). The biases of ratings (leniency, position, length) are documented in the preference-modelling literature ([Zheng et al. 2023](#references); [Singhal et al. 2023](#references)). Here all of it runs on a simulator in which each conversation has a hidden quality, so every claim can be checked against the truth.

## Why this matters

Users are the only source of data that shows what your application is really asked and how well it answers. It is also the cheapest source once the application is live, because the conversations already exist. The catch is that what users tell you directly is rare and skewed, and what they show by behaviour is plentiful and noisy. This chapter builds the small versions of the pieces: extractors for the behaviour, a measurement of how far each signal can be trusted, a way to combine them, and the checks for the biases that make a feedback score look better or worse than reality. The data you collect also feeds the loops of [12.15](../../12-llms/15-dpo-and-preference-optimization/README.md) and [12.24](../../12-llms/24-dataset-engineering/README.md), which is why the biases matter: they get trained in.

## Intuition

**Two kinds of feedback.** *Explicit* feedback is what users say when you ask: a thumbs up, stars, a free-text comment, a side-by-side vote. *Implicit* feedback is what they do: leave after one message, rephrase the question, press regenerate, edit the answer, copy it, say "that is wrong". Explicit feedback is cleaner but rare; implicit feedback is everywhere but each signal is weak and ambiguous. A user who stops after one message may be satisfied or may have given up.

**Conversation is a feedback channel.** Unlike a search box, a chat lets the user react in natural language, and those reactions are informative: a correction ("no, I meant the second one") says the answer missed; a complaint says what kind of miss (repetition, a wrong fact, too long, tone); a thank-you says it worked. Corrections and complaints can be matched by simple patterns or a small classifier, the same classifiers you would use for any text.

**Explicit feedback is biased in who answers.** Few users press a thumb, and those who do are not a random sample: they are disproportionately the annoyed ones, and a few are fans. A dashboard built on thumbs alone describes the users who like to press buttons.

**When to ask.** Three moments: at the start (before the user has anything to judge, so mostly noise and low response), after the system itself detects a probable failure (high yield, and the user is already looking at the problem), and when the model's own confidence is low. Asking everyone at the end annoys the satisfied majority, who learn to ignore the prompt.

**Biases in what people say.** *Leniency*: raters give higher scores than a calibrated judge would. *Position bias*: in a side-by-side comparison people favour one slot. *Length bias*: longer answers look better even at equal quality. Each can be measured and each has a standard defence: calibrate, randomise the order, and control for length.

**Privacy and consent.** Conversations contain personal data. Tell users what you collect and what it is used for, let them opt out of having their conversations used for training, mask personal data before storage, and keep the retention period short. A feedback pipeline that cannot answer "which conversations were used to train which model" cannot honour a deletion request ([13.12](../12-guardrails/README.md)).

## The idea, precisely

**Coverage and correlation.** For each signal, *coverage* is the share of conversations where it is present and *correlation* is its Pearson correlation with the (hidden) quality. A signal with high correlation and tiny coverage is accurate but useless for monitoring; one with high coverage and low correlation is a noisy early warning.

**AUROC.** To compare signals on one scale, ask how well each ranks good conversations above bad ones: the area under the ROC curve is the probability that a random good conversation scores above a random bad one. 0.5 is chance, 1.0 is perfect. Signals whose sign is reversed (more regenerations means worse) are flipped so that the number is read as strength.

**Combining signals.** A logistic regression on all signals together, trained on conversations labelled good or bad, gives a probability of quality that uses each signal where it is informative. It needs labelled conversations, which you can get from human review of a sample ([13.17](../17-evaluation-criteria-and-model-selection/README.md)).

**Preference pairs.** If a user regenerated or edited the answer, the final version is preferred to the first. That gives pairs (prompt, chosen, rejected) in the format DPO expects ([12.15](../../12-llms/15-dpo-and-preference-optimization/README.md)), at no labelling cost, with the caveat that the user is a noisy and biased annotator.

**Position-bias correction.** If the left slot gains `b` in probability and model A wins a share `w` when neither slot matters, a design that always puts A on the right measures `w − b`; a design that randomises the side measures `w` on average, because the two biases cancel.

## Build it

### Step 1: simulated conversations

Each conversation has a hidden quality drawn from a Beta distribution. Quality drives what the user does: bad conversations produce corrections and complaints, regenerations and early exits; good ones produce thanks. Thumbs are rare and weighted towards unhappy users.

```python
import numpy as np
from user_feedback import *

convs = make_conversations(4000, seed=0)
q = np.array([c.quality for c in convs])
thumbed = [c for c in convs if c.thumbs != 0]
print(f"conversations {len(convs)}, mean quality {q.mean():.2f}")
print(f"with a thumb: {len(thumbed)} ({len(thumbed) / len(convs):.1%}), positive share {np.mean([c.thumbs > 0 for c in thumbed]):.0%}")
print(f"mean quality of thumbed conversations {np.mean([c.quality for c in thumbed]):.2f}")
bad = next(c for c in convs if c.quality < 0.25 and len(c.user_messages) > 2)
print("a bad conversation:", bad.user_messages, "regenerations", bad.regenerations)
```

Expected output:

```text
conversations 4000, mean quality 0.58
with a thumb: 143 (3.6%), positive share 45%
mean quality of thumbed conversations 0.45
a bad conversation: ['Ok, and shipping costs?', 'This is wrong, the date is different.', 'Actually, I wanted the monthly plan.', 'No, I meant the second invoice.'] regenerations 1
```

Only a few percent of conversations carry a thumb, and the thumbed ones are worse than average: a thumbs-based dashboard would report a quality lower than the truth, for the users who chose to speak.

### Step 2: extracting implicit signals

Small, testable extractors: a correction counter (messages that open with a correction phrase), a complaint classifier (repetition, wrong, length, tone), a flag for leaving after one exchange, and a bag-of-words sentiment classifier trained on a few labelled messages.

```python
for m in ["No, I meant the second invoice.", "That's not what I asked.", "Too long, just give me the answer.",
          "You keep repeating yourself.", "Thanks, that works.", "What is the refund window?"]:
    print(f"{m:38s} corrections {count_corrections([m])}  complaint {complaint_type(m)}")
clf = SentimentClassifier()
for m in ["Great, perfect.", "This is wrong, the date is different.", "Show me the invoice."]:
    print(f"{m:38s} P(positive) {clf.positive(m):.2f}")
```

Expected output:

```text
No, I meant the second invoice.        corrections 1  complaint None
That's not what I asked.               corrections 1  complaint None
Too long, just give me the answer.     corrections 0  complaint length
You keep repeating yourself.           corrections 0  complaint repetition
Thanks, that works.                    corrections 0  complaint None
What is the refund window?             corrections 0  complaint None
Great, perfect.                        P(positive) 0.78
This is wrong, the date is different.  P(positive) 0.10
Show me the invoice.                   P(positive) 0.14
```

Pattern matching catches the phrasings it was written for and misses the rest; the classifier generalises a little further but is only as good as its few training messages. A neutral question scores low as well (0.14), because the toy classifier has seen only praise and complaints; it separates praise from complaint and says little about neutral text. In production you would train on a labelled sample of your own conversations.

### Step 3: how far can each signal be trusted

For every signal, coverage and correlation with the hidden quality, then the AUROC for telling good (quality above 0.5) from bad conversations, and the AUROC of a logistic regression that combines them all, trained on one half and evaluated on the other.

```python
table = signal_table(convs, clf)
print(f"{'signal':15s} {'coverage':>9s} {'corr with quality':>18s}")
for k, v in table.items():
    print(f"{k:15s} {v['coverage']:9.1%} {v['corr_with_quality']:+18.3f}")
res = combine_signals(convs[:2000], convs[2000:], clf)
print()
for k, v in res.items():
    print(f"AUROC {k:15s} {v:.3f}")
```

Expected output:

```text
signal           coverage  corr with quality
stopped_early       41.1%             -0.226
corrections         15.3%             -0.154
complaints           9.7%             -0.115
regenerations       40.3%             -0.383
turns              100.0%             +0.203
last_sentiment     100.0%             +0.276
thumbs               3.6%             +0.092

AUROC stopped_early   0.592
AUROC corrections     0.553
AUROC complaints      0.531
AUROC regenerations   0.669
AUROC turns           0.595
AUROC last_sentiment  0.636
AUROC thumbs          0.510
AUROC combined        0.763
```

No single signal separates good from bad well, and thumbs are close to chance (0.51) because they are almost never present and are mixed in sign. Regenerations and the sentiment of the last message are the strongest single signals. The combined model beats every one of them, because the signals fail in different conversations. That is the argument for collecting many weak signals instead of waiting for strong ones.

### Step 4: behaviour as preference data

```python
pairs = make_preference_pairs(convs)
print(len(pairs), "preference pairs from", len(convs), "conversations")
print(pairs[0])
rate = len(pairs) / len(convs)
print(f"share of conversations that yield a pair: {rate:.0%}")
mean_q_pairs = np.mean([c.quality for c in convs if c.regenerations or c.edited])
print(f"mean quality of the conversations that produced pairs: {mean_q_pairs:.2f} against {q.mean():.2f} overall")
```

Expected output:

```text
1733 preference pairs from 4000 conversations
{'prompt': 'question 1', 'chosen': 'better answer 1 (b)', 'rejected': 'draft answer 1 (a)'}
share of conversations that yield a pair: 43%
mean quality of the conversations that produced pairs: 0.48 against 0.58 overall
```

Almost half of the conversations produce a pair without anyone labelling anything. They also come from the worse conversations, so the pairs say a lot about the model's failures and little about what it does well, and they carry the user's biases (for instance, a preference for the longer of two answers, step 7). Treat them as a source for DPO-style training ([12.15](../../12-llms/15-dpo-and-preference-optimization/README.md)) that you filter and mix with other data ([12.24](../../12-llms/24-dataset-engineering/README.md)). If the model trained on this data is what produces the next round of conversations, the loop can feed on its own habits: see the feedback-loop discussion in [15.14](../../15-system-design/14-ml-system-design/README.md).

### Step 5: when to ask

Three policies, compared per 1,000 conversations. Failures are conversations with quality below 0.4; the annoyed share is the part of the prompts shown to satisfied users (quality above 0.7).

```python
res = ask_strategies(convs)
print(f"{'policy':24s} {'prompts':>8s} {'failures heard':>15s} {'heard per 100 prompts':>22s} {'annoyed share':>14s}")
for k, v in res.items():
    print(f"{k:24s} {v['prompts']:8.0f} {v['failures_heard']:15.1f} {v['heard_per_100_prompts']:22.1f} {v['annoyed_share']:14.2f}")
```

Expected output:

```text
policy                    prompts  failures heard  heard per 100 prompts  annoyed share
at start                     1000            23.0                    2.3           0.34
after detected failure        211            67.5                   32.0           0.10
when confidence is low        250            43.5                   17.4           0.03
```

Asking everybody at the start shows the prompt a thousand times and hears few failures, and a third of the prompts reach satisfied users. Asking after a detected failure shows far fewer prompts and hears many more failures per prompt, and almost no satisfied user sees it. Triggering on low model confidence sits in between and needs no user-behaviour detector, only a confidence estimate ([13.17](../17-evaluation-criteria-and-model-selection/README.md)). The price of the targeted policies is coverage of the failures the detector misses, so keep a small random sample for calibration.

### Step 6: leniency in ratings

A rater who is a little generous shifts every star upwards. The mean rises, and the share of top ratings rises faster than the mean, since the scale is capped at five.

```python
for leniency in (0.0, 0.4, 0.8):
    mean, truth, top = mean_rating_vs_truth(convs, leniency)
    print(f"leniency {leniency:.1f}: mean stars {mean:.2f}  (unbiased {truth:.2f})  share of 5 stars {top:.0%}")
```

Expected output:

```text
leniency 0.0: mean stars 3.32  (unbiased 3.32)  share of 5 stars 13%
leniency 0.4: mean stars 3.69  (unbiased 3.32)  share of 5 stars 24%
leniency 0.8: mean stars 4.03  (unbiased 3.32)  share of 5 stars 38%
```

A leniency of 0.8 stars lifts the mean from 3.3 to 4.0 and triples the share of five-star ratings, with no change in the product. Compare ratings only across time and versions with the same raters and the same interface, and do not read the absolute level as a quality percentage.

### Step 7: position and length bias

Position first: model A truly wins 50 percent of the time, voters add 10 points to the left slot, and A is either always on the right or randomly on either side.

```python
for true in (0.5, 0.6):
    fixed = side_by_side(true, 20000, 0.1, randomise=False)
    rand = side_by_side(true, 20000, 0.1, randomise=True)
    print(f"true win rate {true:.2f}: A always on the right {fixed:.3f}, sides randomised {rand:.3f}")
fit = length_bias_fit()
print({k: round(v, 2) for k, v in fit.items()})
```

Expected output:

```text
true win rate 0.50: A always on the right 0.399, sides randomised 0.504
true win rate 0.60: A always on the right 0.496, sides randomised 0.601
{'quality_coef': 1.22, 'length_coef': 1.19, 'longer_wins_when_equal_quality': 0.64}
```

The position bias here is 10 points. With A always on the right, a model that is as good as its rival appears to lose, and a better one appears nearly even; randomising the side removes the bias on average. For length, the fit of "first answer chosen" on the quality difference and the length difference shows the length coefficient almost as large as the quality coefficient: voters are swayed by length about as much as by quality. Put length in the regression, or compare answers of similar length, before using votes to rank models or to build preference pairs.

## Use it

Scikit-learn's metric gives the same AUROC, and the standard logistic regression is what our combiner uses:

```python
from sklearn.metrics import roc_auc_score

good = np.array([int(c.quality > 0.5) for c in convs])
regen = np.array([c.regenerations for c in convs])
ours = auroc(-regen[:2000].astype(float), good[:2000])
sk = roc_auc_score(good[:2000], -regen[:2000])
print(f"AUROC of 'fewer regenerations': ours {ours:.3f}  sklearn {sk:.3f}")
```

Expected output:

```text
AUROC of 'fewer regenerations': ours 0.672  sklearn 0.675
```

Our version compares the first 600 good and 600 bad conversations only, to stay fast, so it agrees with the full computation up to sampling noise. For real feedback logs, a labelling and annotation tool such as Argilla or Label Studio and an experiment platform for the randomised comparisons are the usual choices; both need a service, so they appear here as a sketch:

```python
# no-run
import argilla as rg

dataset = rg.Dataset(name="chat-feedback", settings=rg.Settings(fields=[rg.TextField(name="conversation")],
                     questions=[rg.LabelQuestion(name="good", labels=["yes", "no"])]))
dataset.create()
```

## Common mistakes

- **Reading thumbs as the quality of the product.** Few users press them and they are not a random sample; use them as one signal among several.
- **Asking everyone for feedback.** The satisfied majority learns to dismiss the prompt. Ask after a likely failure or at low confidence, and keep a random sample.
- **Trusting one implicit signal.** Leaving after one message can mean satisfied or gave up. Combine signals and calibrate against a labelled sample.
- **Comparing star levels across raters or interfaces.** Leniency shifts everything. Compare like with like.
- **Fixed answer order in side-by-side tests.** Position bias becomes your result. Randomise the sides.
- **Ignoring length.** Voters like long answers; a model trained on those votes learns to ramble.
- **Training on feedback without a consent and retention story.** Personal data in conversations needs a lawful basis, masking and a way to delete.
- **Letting the loop close on itself.** A model trained on the preferences of the conversations it produced narrows toward what its past users liked; keep fresh, randomly sampled data in the mix.

## Summary

- Explicit feedback is clean but rare and skewed: about 3.6 percent of conversations carried a thumb, and those conversations were worse than average (0.45 against 0.58).
- Implicit signals are everywhere but individually weak; single-signal AUROCs were 0.51 to 0.67, and a logistic combination of all of them reached 0.76.
- Regenerations and edits give preference pairs for free: 1,733 pairs from 4,000 conversations, though from the worse conversations and with the user's biases.
- Ask at the moment of failure: 32 failures heard per 100 prompts after a detected failure against 2.3 when asking at the start, and a third of the annoyance (0.10 of prompts reaching satisfied users against 0.34).
- Ratings are lenient: 0.8 stars of leniency moved the mean from 3.3 to 4.0 and the five-star share from 13 to 38 percent.
- Randomise the sides of a comparison and control for length; a fixed side turned a true 50 percent into 40, and the length coefficient was as large as the quality coefficient.
- Collect with consent, mask personal data, and keep a record of which feedback trained which model.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 10 (user feedback: extracting conversational feedback, feedback design, feedback limitations).
- Zheng, L., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. https://arxiv.org/abs/2306.05685
- Singhal, P., Goyal, T., Xu, J., Durrett, G. (2023). A long way to go: investigating length correlations in RLHF. https://arxiv.org/abs/2310.03716
- Rafailov, R., et al. (2023). Direct Preference Optimization. https://arxiv.org/abs/2305.18290
- Scikit-learn documentation: `roc_auc_score`, `LogisticRegression`. https://scikit-learn.org/stable/
