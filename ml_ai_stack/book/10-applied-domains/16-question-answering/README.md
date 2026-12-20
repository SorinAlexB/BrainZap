# 10.16 Question answering

> Track: **Deep** · Time: ~85 min · Prerequisites: [12.3 Encoder models: BERT](../../12-llms/03-encoder-models-bert/README.md), [13.3 Embeddings and vector search](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md), [12.19 Evaluating LLMs](../../12-llms/19-evaluating-llms/README.md)
>
> You will be able to: frame reading comprehension as predicting an answer's start and end positions, train an extractive reader, decode the best valid span, score answers with SQuAD exact match and F1, handle unanswerable questions with a no-answer score and a threshold tuned on held-out data, retrieve passages with BM25, and build and debug an open-domain retriever-reader system by attributing each error to retrieval or reading.

**Origin.** Reading comprehension as a benchmark took off with SQuAD ([Rajpurkar et al. 2016](#references)), whose answers are spans of a Wikipedia paragraph; SQuAD 2.0 ([Rajpurkar, Jia and Liang 2018](#references)) added unanswerable questions. BERT ([Devlin et al. 2019](#references)) set the standard recipe used here: encode question and passage together and predict start and end positions. Open-domain QA as retrieve-then-read is DrQA ([Chen et al. 2017](#references)); dense retrieval is DPR ([Karpukhin et al. 2020](#references)) and retrieval-augmented generation is RAG ([Lewis et al. 2020](#references)). BM25 comes from [Robertson and Zaragoza 2009](#references). Retrieval-augmented generation with LLMs is built in [13.4](../../13-llm-and-agent-engineering/04-retrieval-augmented-generation/README.md); this chapter is the extractive, measurable core underneath it.

## Why this matters

Search engines answer questions with a highlighted span, customer-support bots point to the paragraph of the manual that holds the answer, legal and medical tools extract a clause or a dosage, and every RAG system is a retriever followed by a reader. Extractive QA is still used where answers must be verbatim and attributable, it is cheap enough to run on a CPU, and its evaluation (exact match, F1, no-answer accuracy, retrieval recall) is the vocabulary used to debug generative systems too. Knowing whether a wrong answer came from retrieval or from reading is the single most useful diagnosis in a QA or RAG system.

## Intuition

If the answer is somewhere in the passage, the model does not have to generate it; it only has to point at it. Reading the question and the passage together, it scores every token as a possible start and every token as a possible end, and the best pair is the answer. To say "the passage does not answer this", it points at a special token instead.

```mermaid
flowchart LR
  q([Question]):::client --> ret[Retriever: BM25 or<br/>dense embeddings]:::service
  corpus[(Passage collection)]:::data --> ret
  ret -->|"top-k passages"| read[Reader: encode question + passage,<br/>score start and end of every token]:::service
  ret -->|"answer passage not in top k"| miss[Retrieval miss:<br/>the reader cannot recover]:::risk
  read --> span{"Best span score vs<br/>no-answer score"}
  span -->|"span wins"| ans([Answer text with<br/>its source passage]):::client
  span -->|"no-answer wins by<br/>more than threshold"| abst([No answer]):::client
  read -->|"distractor sentence<br/>about someone else"| wrong[Plausible wrong span]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

An open-domain system can fail in two places: the retriever never shows the reader the right passage, or the reader picks the wrong span; the threshold on the right decides when to abstain.

## The idea, precisely

**Extractive QA.** Input: [CLS] question [SEP] passage. An encoder produces a vector h_i per token; two linear heads give start scores s_i = w_s · h_i and end scores e_i = w_e · h_i. Training minimises the cross-entropy of the gold start position under softmax(s) plus that of the gold end under softmax(e). At inference, the answer is the span (i, j) with i ≤ j < i + L_max that maximises s_i + e_j: taking the two argmaxes separately can give an end before the start or an absurdly long span.

**Unanswerable questions.** Train no-answer examples to point both start and end at [CLS] (position 0). At inference compare the null score s_0 + e_0 with the best span score and abstain when null − span > τ. τ trades wrong answers against missed answers and must be tuned on held-out data, because the two scores are not calibrated probabilities.

**Metrics.** SQuAD normalises both answers (lower case, remove punctuation and the articles a, an, the, collapse spaces). **Exact match (EM)** is 1 if they are equal. **F1** treats them as bags of tokens: precision and recall of shared tokens, which gives partial credit to "the city of Lyon" against "Lyon". With several reference answers take the maximum. For SQuAD 2.0, an abstention is correct exactly when the reference is empty.

**Retrieval.** **BM25** scores a passage d for a query q by Σ over query terms t of idf(t) · tf(t, d)(k₁ + 1) / (tf(t, d) + k₁(1 − b + b·|d|/avgdl)): rare terms count more (idf), repeated terms saturate (k₁), and long passages are penalised (b). Dense retrievers embed question and passage and use cosine similarity ([13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)); hybrids combine both. **Recall@k** is the fraction of questions whose answer passage is in the top k.

**Open-domain QA.** Retrieve k passages, read each, and return the span with the highest score across passages. End-to-end accuracy is bounded by recall@k; larger k raises recall but gives the reader more distractors.

**Beyond extraction.** Generative readers (T5, LLMs) write the answer and can combine facts from several passages (multi-hop), but can also state answers not in the passages; extractive answers are verifiable by construction.

## Build it

The code is in [`src/question_answering.py`](src/question_answering.py). The data are short biographies of invented people (birthplace, birth year, job, favourite food, instrument), with facts in random order, varied phrasing, and a 30% chance of a distractor sentence about someone else. Questions are asked about people the reader never saw in training.

### Step 1: the data and the metrics

```python
import numpy as np
import torch
from question_answering import *

people = make_people(700, seed=0)
train = make_squad(people[:500], per_person=3, seed=1)
test = make_squad(people[550:700], per_person=2, seed=2)
ex = train[0]
print("Q:", ex["question"])
print("C:", ex["context"])
print("A:", ex["answer"], "| token span", ex["span"], "->", tokenize(ex["context"])[ex["span"][0]:ex["span"][1] + 1])
print("train", len(train), "test", len(test), "| people in both:",
      len({e["name"] for e in train} & {e["name"] for e in test}))
for pred, gold in [("Lyon", "lyon"), ("the city of Lyon", "Lyon"), ("Lyon, France", "Lyon"), ("Paris", "Lyon"), ("", "")]:
    print(f"pred {pred!r:20} gold {gold!r:7} EM {exact_match(pred, gold):.0f}  F1 {f1_score(pred, gold):.2f}")
```

Expected output:

```text
Q: when was aiko evans born ?
C: born in basel , aiko evans grew up near the sea . in 1945 , aiko evans was born . for many years aiko evans has been a chemist . on weekends aiko evans plays the harp . the favourite food of aiko evans is fish .
A: 1945 | token span (13, 13) -> ['1945']
train 1500 test 300 | people in both: 0
pred 'Lyon'               gold 'lyon'  EM 1  F1 1.00
pred 'the city of Lyon'   gold 'Lyon'  EM 0  F1 0.50
pred 'Lyon, France'       gold 'Lyon'  EM 0  F1 0.67
pred 'Paris'              gold 'Lyon'  EM 0  F1 0.00
pred ''                   gold ''      EM 1  F1 1.00
```

Normalisation makes "Lyon" and "lyon" equal; F1 gives partial credit for extra words, and two empty strings match, which is how a correct abstention is scored.

### Step 2: train a reader and decode spans

```python
vocab = QAVocab(train)
reader = train_reader(train, vocab, epochs=15, lr=3e-3)
print("joint best span:     EM %.3f  F1 %.3f" % evaluate(predict(reader, vocab, test), test))
print("independent argmaxes: EM %.3f  F1 %.3f" % evaluate(predict(reader, vocab, test, independent=True), test))
preds = predict(reader, vocab, test)
for rel in RELATIONS:
    sub = [(p, e) for p, e in zip(preds, test) if e["rel"] == rel]
    print(f"  {rel:10} EM {np.mean([exact_match(p, e['answer']) for p, e in sub]):.3f} ({len(sub)} questions)")
for p, e in list(zip(preds, test))[:60]:
    if p != e["answer"]:
        print("error example ->", e["question"], "| predicted", repr(p), "| gold", repr(e["answer"]))
        break
```

Expected output:

```text
joint best span:     EM 0.917  F1 0.917
independent argmaxes: EM 0.917  F1 0.917
  born       EM 1.000 (56 questions)
  year       EM 0.754 (61 questions)
  job        EM 0.926 (54 questions)
  food       EM 0.971 (69 questions)
  instrument EM 0.933 (60 questions)
error example -> what does quinn moreau do for a living ? | predicted 'bergen' | gold 'sculptor'
```

The reader answers most questions about people it has never seen, because it learned where answers sit relative to the question's words rather than memorising facts. Searching for the best valid span gives the same result as two independent argmaxes here, because every answer is a single word; with multi-word answers, independent argmaxes can put the end before the start. Birth years are the hardest, because a year sits right next to a city in the same sentence; the errors are spans of the wrong type, or the right type from a distractor sentence about someone else.

### Step 3: questions with no answer

A third of the questions now ask about a fact the passage leaves out. We pick the threshold on a validation set of other people and report on the test set.

```python
train2 = make_squad(people[:500], per_person=3, unanswerable=0.33, seed=3)
val2 = make_squad(people[500:550], per_person=3, unanswerable=0.33, seed=4)
test2 = make_squad(people[550:700], per_person=2, unanswerable=0.33, seed=5)
print("no-answer share in test:", round(np.mean([e["answer"] == "" for e in test2]), 3))
print("reader trained without no-answer examples, on the new test: EM %.3f" % evaluate(predict(reader, vocab, test2), test2)[0])
vocab2 = QAVocab(train2)
reader2 = train_reader(train2, vocab2, epochs=15, lr=3e-3)
grid = [-6, -4, -2, 0, 2, 4, 6]
val_em = {t: evaluate(predict(reader2, vocab2, val2, null_threshold=t), val2)[0] for t in grid}
best_t = max(grid, key=lambda t: val_em[t])
print("validation EM by threshold:", {t: round(v, 3) for t, v in val_em.items()}, "-> chosen", best_t)
p2 = predict(reader2, vocab2, test2, null_threshold=best_t)
has = [e["answer"] != "" for e in test2]
print("test EM %.3f" % evaluate(p2, test2)[0],
      "| answerable EM %.3f" % np.mean([exact_match(p, e["answer"]) for p, e, h in zip(p2, test2, has) if h]),
      "| correct abstentions %.3f" % np.mean([p == "" for p, h in zip(p2, has) if not h]))
```

Expected output:

```text
no-answer share in test: 0.307
reader trained without no-answer examples, on the new test: EM 0.630
validation EM by threshold: {-6: 0.54, -4: 0.613, -2: 0.653, 0: 0.66, 2: 0.66, 4: 0.667, 6: 0.653} -> chosen 4
test EM 0.743 | answerable EM 0.760 | correct abstentions 0.707
```

A reader that never learned to abstain must answer every question, so it gets at most the answerable two-thirds right. Training with no-answer examples and tuning the threshold on held-out people lets it decline most questions it cannot answer, at some cost on the answerable ones: the threshold is a product decision about which error is worse.

### Step 4: retrieval with BM25

Now there is no given passage: one biography per person, 700 in all, and the question must find its own.

```python
rng = __import__("random").Random(7)
passages = [passage_for(p, rng) for p in people]
bm25 = BM25([tokenize(p) for p in passages])
qs = make_squad(people[550:700], per_person=2, seed=8)
owner = {p["name"]: i for i, p in enumerate(people)}
gold_idx = [owner[e["name"]] for e in qs]
for k in (1, 3, 10):
    hits = [g in bm25.top([t for t in tokenize(e["question"]) if t not in STOP], k) for e, g in zip(qs, gold_idx)]
    print(f"recall@{k:2}: {np.mean(hits):.3f}")
```

Expected output:

```text
recall@ 1: 1.000
recall@ 3: 1.000
recall@10: 1.000
```

Every question names its person, and that rare pair of words appears five times in the right biography, so BM25 finds it every time. Real questions are rarely this kind to lexical retrieval: when they paraphrase instead of repeating the passage's words, dense or hybrid retrievers are needed ([13.3](../../13-llm-and-agent-engineering/03-embeddings-and-vector-search/README.md)).

### Step 5: open-domain QA, and comparing answers across passages

```python
for k in (1, 3, 5):
    row = []
    for w in (0.0, 0.5, 2.0):
        em = np.mean([exact_match(open_domain_answer(reader, vocab, bm25, passages, e["question"], k=k,
                                                     retrieval_weight=w)[0], e["answer"]) for e in qs])
        row.append(f"retrieval weight {w}: EM {em:.3f}")
    print(f"k={k}: " + " | ".join(row))
```

Expected output:

```text
k=1: retrieval weight 0.0: EM 0.930 | retrieval weight 0.5: EM 0.930 | retrieval weight 2.0: EM 0.930
k=3: retrieval weight 0.0: EM 0.340 | retrieval weight 0.5: EM 0.673 | retrieval weight 2.0: EM 0.923
k=5: retrieval weight 0.0: EM 0.213 | retrieval weight 0.5: EM 0.580 | retrieval weight 2.0: EM 0.917
```

Retrieval is perfect, yet reading three passages instead of one ruins the answers when the reader's span score alone picks the winner. The reader was trained on one passage at a time, so its scores are not comparable across passages: a confident span about the wrong person in another biography beats a less confident span in the right one. Adding the retriever's score fixes it, because the two stages carry different evidence (the retriever knows whose biography it is). The other standard fixes are training the reader on several passages at once with a shared softmax, or with wrong-passage examples labelled "no answer" ([exercise 5](exercises.md)). More context is not free.

## Use it

Hugging Face's `pipeline("question-answering", model="deepset/roberta-base-squad2")` runs exactly this recipe with a pretrained encoder, including the null threshold (`handle_impossible_answer=True`). Haystack and LlamaIndex wire retrievers to readers or LLMs. The official SQuAD evaluation script uses the same normalisation as ours; its documented behaviour on a few cases:

```python
cases = [("The Normans", "Normans", 1.0, 1.0), ("in the 10th century", "10th century", 0.0, 0.8),
         ("Denmark, Iceland and Norway", "Denmark, Iceland and Norway", 1.0, 1.0), ("Rollo", "Richard I", 0.0, 0.0)]
for pred, gold, em_expected, f1_expected in cases:
    assert exact_match(pred, gold) == em_expected and abs(f1_score(pred, gold) - f1_expected) < 1e-9
print("EM and F1 agree with the SQuAD definitions on all", len(cases), "cases")
```

Expected output:

```text
EM and F1 agree with the SQuAD definitions on all 4 cases
```

## Common mistakes

- **Taking the start and end argmaxes independently.** Constrain end ≥ start and cap the answer length.
- **Tuning the no-answer threshold on the test set**, or not at all: the null and span scores are not calibrated.
- **Evaluating open-domain QA only end to end.** Measure retrieval recall@k separately and attribute each error.
- **Comparing raw reader scores across passages.** Scores from independently read passages are not calibrated; combine them with the retrieval score or train the reader on multiple passages.
- **Truncating long passages** so the answer falls outside the window. Split documents into overlapping windows (stride) and take the best span over windows.
- **Ignoring answer variants.** Use several references and the max over them, or F1, before calling an answer wrong.
- **Assuming a generative reader is grounded.** Check that the answer appears in, or is supported by, the retrieved text.

## Summary

- Extractive QA scores every token as a start and an end; the answer is the best valid span, and [CLS] stands for "no answer".
- SQuAD EM and F1 compare normalised answers; F1 gives partial credit.
- No-answer handling needs training examples and a threshold tuned on held-out data.
- BM25 ranks passages by rare, repeated query terms with length normalisation; recall@k bounds end-to-end accuracy.
- Open-domain errors split into retrieval misses and reading errors; reading more passages only helps if their answers' scores are comparable, for example by adding the retrieval score.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Rajpurkar, P., Zhang, J., Lopyrev, K., Liang, P. (2016). SQuAD: 100,000+ questions for machine comprehension of text. *EMNLP 2016*. https://arxiv.org/abs/1606.05250
- Chen, D., Fisch, A., Weston, J., Bordes, A. (2017). Reading Wikipedia to answer open-domain questions. *ACL 2017*. https://arxiv.org/abs/1704.00051
- Rajpurkar, P., Jia, R., Liang, P. (2018). Know what you don't know: unanswerable questions for SQuAD. *ACL 2018*. https://arxiv.org/abs/1806.03822
- Devlin, J., Chang, M.-W., Lee, K., Toutanova, K. (2019). BERT: pre-training of deep bidirectional transformers for language understanding. *NAACL 2019*. https://arxiv.org/abs/1810.04805
- Robertson, S., Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4). https://doi.org/10.1561/1500000019
- Karpukhin, V. et al. (2020). Dense passage retrieval for open-domain question answering. *EMNLP 2020*. https://arxiv.org/abs/2004.04906
- Lewis, P. et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS 2020*. https://arxiv.org/abs/2005.11401
- Kwiatkowski, T. et al. (2019). Natural Questions: a benchmark for question answering research. *TACL*, 7. https://aclanthology.org/Q19-1026/
- Jurafsky, D., Martin, J. H. (2025). *Speech and Language Processing* (3rd ed. draft), chapter 14. https://web.stanford.edu/~jurafsky/slp3/
