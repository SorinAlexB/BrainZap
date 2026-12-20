# 10.17 Summarisation

> Track: **Deep** · Time: ~75 min · Prerequisites: [10.4 Classical NLP](../04-classical-nlp/README.md), [10.15 Machine translation](../15-machine-translation/README.md), [12.19 Evaluating LLMs](../../12-llms/19-evaluating-llms/README.md)
>
> You will be able to: implement ROUGE-1, ROUGE-2 and ROUGE-L, explain why the lead baseline is hard to beat on news and when it fails, build extractive summarisers from TF-IDF centrality and TextRank, remove redundancy with maximal marginal relevance, train a supervised extractor from greedy oracle labels, detect unsupported facts that ROUGE ignores, and summarise documents longer than a model's window with map-reduce.

**Origin.** Automatic summarisation began with [Luhn 1958](#references), who scored sentences by frequent words. Centroid-based summarisation is [Radev et al. 2004](#references), TextRank is [Mihalcea and Tarau 2004](#references) and LexRank ([Erkan and Radev 2004](#references)) the same idea; maximal marginal relevance is [Carbonell and Goldstein 1998](#references). ROUGE is [Lin 2004](#references). Neural abstractive summarisation took off with pointer-generator networks ([See, Liu and Manning 2017](#references)) and pretrained encoder-decoders such as BART and PEGASUS; supervised extraction with greedy oracle labels is from SummaRuNNer ([Nallapati et al. 2017](#references)). The gap between ROUGE and faithfulness was measured by [Maynez et al. 2020](#references). Context management by summarising for LLM agents is in [13.8](../../13-llm-and-agent-engineering/08-memory-and-context-engineering/README.md).

## Why this matters

Summaries are everywhere in products: email and chat digests, meeting notes, news briefs, search snippets, clinical note summaries, the running memory of an LLM agent. LLMs now write fluent abstractive summaries, which makes the hard part evaluation: a summary can share most of its words with the reference and still state the wrong number or the wrong company. The extractive methods here remain useful as cheap, faithful baselines, as the first stage that selects what an LLM reads when a document is too long, and as a sanity check on generated summaries.

## Intuition

A good summary keeps what is central and drops what is peripheral or repeated. News writers already do half the work: the most important facts come first (the "inverted pyramid"), which is why "take the first sentences" is a strong baseline. Without that structure, a summariser has to find central sentences itself, avoid saying the same thing twice, and, if it writes its own words, not invent facts.

```mermaid
flowchart TD
  doc([Document]):::client --> long{"Longer than the<br/>model's window?"}
  long -->|"yes"| chunks[Split into chunks, summarise each,<br/>then summarise the summaries]:::service
  long -->|"no"| how{"Extract or<br/>abstract?"}
  chunks --> how
  how -->|"extract"| score[Score sentences: position,<br/>centrality, a trained classifier]:::service
  score --> mmr[Select with MMR:<br/>relevant but not redundant]:::service
  how -->|"abstract"| gen[Generate new text<br/>with a seq2seq model or LLM]:::service
  gen -->|"unsupported names<br/>or numbers"| hall[Hallucinated facts]:::risk
  mmr --> summ[(Summary)]:::data
  gen --> summ
  summ --> eval[ROUGE against a reference<br/>+ fact check against the source]:::service
  eval -->|"ROUGE alone"| miss[High score, wrong facts]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

Extraction copies source sentences and so cannot invent facts; abstraction reads better but can, and ROUGE does not notice, so faithfulness needs its own check against the source.

## The idea, precisely

**ROUGE.** ROUGE-N counts overlapping n-grams between a system summary S and a reference R: recall = overlap / n-grams in R, precision = overlap / n-grams in S, usually reported as F1. ROUGE-L uses the longest common subsequence instead, rewarding words in the same order without requiring them to be adjacent. ROUGE measures content overlap with one human summary; it does not measure fluency, faithfulness or coverage of facts phrased differently.

**Extractive summarisation** selects k source sentences.

- *Lead-k*: the first k sentences.
- *Centroid*: represent sentences as TF-IDF vectors and pick those most similar to the document's mean vector.
- *TextRank / LexRank*: build a graph with sentences as nodes and similarities as edge weights, and rank by PageRank, r = (1 − d)/n + d Pᵀ r: a sentence is important if it is similar to other important sentences.
- *Supervised*: label sentences with a **greedy oracle** (repeatedly add the sentence that most increases ROUGE with the reference), then train a classifier on sentence features (position, length, centrality, words) or an encoder.

**Redundancy.** Two central sentences often say the same thing. **MMR** builds the summary greedily, each time adding the sentence that maximises λ·relevance(s) − (1 − λ)·max similarity to the sentences already chosen.

**Abstractive summarisation** generates new text with an encoder-decoder or an LLM ([10.15](../15-machine-translation/README.md) is the same machinery). It can compress and fuse sentences, but it can also produce **unfaithful** content: facts not supported by the source (intrinsic errors contradict it; extrinsic errors add information not in it). Checks range from strict entity and number matching (used here) to question-answering-based and entailment-based metrics (QAGS, SummaC) and LLM judges.

**Long documents.** When a document exceeds the model's window, **map-reduce** summarises chunks independently and then summarises the concatenated chunk summaries; *refine* summarises chunk by chunk, updating a running summary. Both lose cross-chunk context; extractive pre-selection is a cheap alternative.

## Build it

The code is in [`src/summarization.py`](src/summarization.py). The data are synthetic news articles about company events (acquisitions, factories, recalls, launches): a lead sentence, details, a quote, a sentence that repeats the lead in other words, and background unrelated to the event, with a two-sentence reference summary written in different words from the article.

### Step 1: articles and ROUGE

```python
import numpy as np
from summarization import *

articles = make_corpus(400, seed=0)
train, test = articles[:300], articles[300:]
a = test[0]
for i, s in enumerate(a["sentences"]):
    print(i, s)
ref = " ".join(a["reference"])
print("reference:", ref)
for name, cand in [("the reference itself", ref), ("first two sentences", " ".join(a["sentences"][:2])),
                   ("words of the reference, reversed", " ".join(tokens(ref)[::-1]))]:
    r1, r2, rl = rouge_all(cand, ref)
    print(f"{name:34} ROUGE-1 {r1:5.1f}  ROUGE-2 {r2:5.1f}  ROUGE-L {rl:5.1f}")
```

Expected output:

```text
0 kestrel agreed to buy corvane for 5 million euros on monday .
1 the deal gives kestrel control of the battery plant that corvane runs in krakow .
2 the takeover of corvane by kestrel is valued at 5 million euros .
3 about 120 workers at the krakow plant will keep their jobs , the companies said .
4 " this is an important day for us , " said pedro silva , chief executive of kestrel .
5 regulators must still approve the purchase , which is expected to close next year .
6 kestrel was founded more than 60 years ago .
7 shares of kestrel rose 3 percent in early trading .
8 the weather in krakow was mild for the season .
reference: kestrel will buy corvane for 5 million euros . the deal includes the krakow battery plant and its 120 workers .
the reference itself               ROUGE-1 100.0  ROUGE-2 100.0  ROUGE-L 100.0
first two sentences                ROUGE-1  59.1  ROUGE-2  33.3  ROUGE-L  54.5
words of the reference, reversed   ROUGE-1 100.0  ROUGE-2   0.0  ROUGE-L  15.8
```

Reversing the reference keeps every word, so ROUGE-1 is perfect, but bigrams and the longest common subsequence collapse: ROUGE-2 and ROUGE-L are what notice word order.

### Step 2: the lead baseline, and when it fails

```python
shuffled = make_corpus(100, seed=1, shuffle=True)
for name, f in [("random 2", random_k), ("lead-2", lead)]:
    print(f"{name:9} news order {evaluate(f, test).round(1)}   shuffled sentences {evaluate(f, shuffled).round(1)}")
```

Expected output:

```text
random 2  news order [27.3  9.1 20.2]   shuffled sentences [30.8 13.9 25.3]
lead-2    news order [44.7 28.8 42.5]   shuffled sentences [30.7 14.  25. ]
```

On news, the first two sentences beat a random choice by a wide margin, because journalists put the main facts first. Shuffle the sentences and lead-2 drops to near random: its strength is the genre's convention, not understanding. Many published summarisers barely beat lead-3 on news datasets for this reason.

### Step 3: centrality and redundancy

```python
for name, f in [("centroid", centroid), ("TextRank", textrank), ("MMR, lambda 0.6", mmr)]:
    red = np.mean([redundancy(x["sentences"], f(x["sentences"], 2)) for x in test])
    print(f"{name:16} news {evaluate(f, test).round(1)}  shuffled {evaluate(f, shuffled).round(1)}  redundancy {red:.3f}")
idx = centroid(a["sentences"], 2)
print("centroid picks:", [a["sentences"][i] for i in sorted(idx)])
print("MMR picks:     ", [a["sentences"][i] for i in sorted(mmr(a["sentences"], 2))])
```

Expected output:

```text
centroid         news [36.8 17.5 29.2]  shuffled [35.4 16.9 28.3]  redundancy 0.347
TextRank         news [36.8 17.5 29.2]  shuffled [35.4 16.9 28.3]  redundancy 0.347
MMR, lambda 0.6  news [40.2 14.9 30.4]  shuffled [41.7 16.3 31.2]  redundancy 0.043
centroid picks: ['the deal gives kestrel control of the battery plant that corvane runs in krakow .', 'the takeover of corvane by kestrel is valued at 5 million euros .']
MMR picks:      ['the takeover of corvane by kestrel is valued at 5 million euros .', 'the weather in krakow was mild for the season .']
```

Centroid and TextRank do not care about sentence order, so shuffling barely affects them, but they pick sentences that share most of their words with each other (here a detail and the paraphrase of the lead): high redundancy. MMR cuts redundancy to almost nothing and raises ROUGE-1 on average, but look at its second pick in the example: the weather, a sentence that is novel precisely because it is irrelevant. With λ = 0.6 diversity wins too easily, which is why ROUGE-2 drops; λ has to be tuned. On graphs this small, TextRank's PageRank ordering coincides with the simpler centroid ranking.

### Step 4: a supervised extractor

```python
oracle = np.mean([rouge_all(" ".join(x["sentences"][i] for i in sorted(oracle_labels(x))), " ".join(x["reference"]))
                  for x in test], axis=0)
print("greedy oracle (upper bound for 2 sentences):", oracle.round(1))
sup = SupervisedExtractor().fit(train)
print("supervised extractor, news:    ", evaluate(sup, test).round(1))
print("supervised extractor, shuffled:", evaluate(sup, shuffled).round(1))
w = dict(zip(sup.vec.feature_names_, sup.clf.coef_[0]))
print("largest weights:", sorted(w, key=lambda f: -w[f])[:6])
```

Expected output:

```text
greedy oracle (upper bound for 2 sentences): [71.1 48.  64.1]
supervised extractor, news:     [71.1 48.  64.1]
supervised extractor, shuffled: [73.5 52.2 56.1]
largest weights: ['pos=0', 'has_number', 'w=about', 'w=units', 'w=jobs', 'w=company']
```

The oracle shows how much any 2-sentence extract can score against these references. Trained on oracle labels, the extractor learns position (being first is its largest weight) but also what the key sentences contain (numbers, units, jobs), so unlike lead-2 it keeps its score on shuffled articles. On this templated data it matches the oracle; on real news the gap between a trained extractor and the oracle is large.

### Step 5: ROUGE does not check facts

Two corrupted abstractive summaries of the same article (the reference wording with one number changed, or with the company changed), against the supervised extractive summary.

```python
src = " ".join(a["sentences"])
f = a["facts"]
wrong_number = ref.replace(f" {f['number']} ", " 9000 ")
other = next(c for c in COMPANIES if c not in tokens(src))
wrong_company = ref.replace(f["company"], other)
extract = " ".join(a["sentences"][i] for i in sorted(sup(a["sentences"], 2)))
for name, s in [("reference", ref), ("wrong number", wrong_number), ("wrong company", wrong_company),
                ("extractive summary", extract)]:
    r1, r2, rl = rouge_all(s, ref)
    print(f"{name:20} ROUGE-1 {r1:5.1f} ROUGE-L {rl:5.1f} | unsupported facts: {sorted(unsupported_facts(s, src)) or 'none'}")
corrupt = []
for x in test:
    r = " ".join(x["reference"])
    bad = r.replace(f" {x['facts']['number']} ", " 9000 ")
    corrupt.append((rouge_all(bad, r)[0], fact_precision(bad, " ".join(x["sentences"]))))
print(f"over the test set, one wrong number: mean ROUGE-1 {np.mean([c[0] for c in corrupt]):.1f}, mean fact precision {np.mean([c[1] for c in corrupt]):.3f}")
```

Expected output:

```text
reference            ROUGE-1 100.0 ROUGE-L 100.0 | unsupported facts: none
wrong number         ROUGE-1  94.7 ROUGE-L  94.7 | unsupported facts: ['9000']
wrong company        ROUGE-1  94.7 ROUGE-L  94.7 | unsupported facts: ['norvik']
extractive summary   ROUGE-1  63.6 ROUGE-L  45.5 | unsupported facts: none
over the test set, one wrong number: mean ROUGE-1 94.7, mean fact precision 0.795
```

A summary with the wrong number or the wrong company keeps over 90 ROUGE-1 against the reference, while the strict fact check flags the invented token immediately. The extractive summary has a lower ROUGE than the corrupted ones yet states nothing false. This is the central evaluation problem for abstractive systems and LLM summaries: overlap metrics reward the wrong thing, so faithfulness needs its own measurement.

### Step 6: documents longer than the window

Concatenate four articles into one 36-sentence digest whose reference is the union of their summaries, and ask for 8 sentences.

```python
digests = []
for i in range(0, 100, 4):
    group = test[i:i + 4]
    digests.append({"sentences": sum([g["sentences"] for g in group], []), "reference": sum([g["reference"] for g in group], [])})
for name, fn in [("lead-8", lead), ("centroid over the whole digest", centroid),
                 ("map-reduce with centroid", lambda s, k: map_reduce(s, k, chunk=9, per_chunk=2)),
                 ("map-reduce with the supervised extractor", lambda s, k: map_reduce(s, k, 9, 2, summarise=sup))]:
    print(f"{name:42} {evaluate(fn, digests, k=8).round(1)}")
```

Expected output:

```text
lead-8                                     [32.2 13.7 24. ]
centroid over the whole digest             [26.5  6.  19.8]
map-reduce with centroid                   [42.4 17.9 31.2]
map-reduce with the supervised extractor   [72.1 49.5 64.3]
```

Lead-8 only covers the first article and a bit of the second. Centroid over the whole digest favours sentences about whatever topics dominate the mixture. Summarising each chunk first guarantees every part is represented before the final selection; real systems use the same map-reduce pattern to feed long documents to LLMs, with the same risk that facts spanning chunks are lost.

## Use it

Hugging Face's `pipeline("summarization", model="facebook/bart-large-cnn")` gives a pretrained abstractive summariser, `sumy` implements LexRank, TextRank and Luhn, and Google's `rouge-score` package is the reference ROUGE (with stemming and its own tokeniser, so absolute numbers differ slightly from ours). Our ROUGE-L agrees with the LCS definition on a hand-checked case:

```python
s = "police killed the gunman"
r = "police kill the gunman"
print("LCS", lcs_length(tokens(s), tokens(r)), "-> ROUGE-L F1", round(rouge_l(s, r)["f"], 4), "(by hand: 3/4 = 0.75)")
print("ROUGE-2:", rouge_n("the cat sat on the mat", "the cat lay on the mat", 2))
```

Expected output:

```text
LCS 3 -> ROUGE-L F1 0.75 (by hand: 3/4 = 0.75)
ROUGE-2: {'r': 0.6, 'p': 0.6, 'f': 0.6}
```

For LLM summaries in production: evaluate faithfulness with an entailment- or QA-based metric or an LLM judge calibrated against human labels, check named entities and numbers against the source, and ask whether the summary covers what the reader needs, which a single reference cannot tell you.

## Common mistakes

- **Not comparing with lead-k.** On news a sophisticated model that does not beat lead-3 has learned the genre, not the task.
- **Reporting ROUGE without its variant and settings** (F1 or recall, stemming, tokenisation), or comparing numbers from different implementations.
- **Using ROUGE as the only metric for abstractive or LLM summaries.** It does not detect hallucinated names and numbers.
- **Ignoring redundancy.** Centrality-based selection happily picks the same fact twice.
- **Truncating long inputs silently.** Use map-reduce, refine or extractive pre-selection, and check that late parts of the document are represented.
- **Evaluating with a single reference** when many summaries are valid; use several references or reference-free checks.

## Summary

- ROUGE-1/2/L measure n-gram and subsequence overlap with a reference; ROUGE-2 and ROUGE-L are sensitive to order, none checks facts.
- Lead-k is strong on news because of the inverted pyramid and collapses when that structure is absent.
- Centroid and TextRank pick central sentences but repeat themselves; MMR trades relevance for novelty.
- Supervised extractors trained on greedy oracle labels learn what makes a sentence summary-worthy, independent of position.
- A summary with one wrong number keeps a high ROUGE; check unsupported entities and numbers against the source.
- Map-reduce covers long documents by summarising chunks before summarising the summaries.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Luhn, H. P. (1958). The automatic creation of literature abstracts. *IBM Journal of Research and Development*, 2(2), 159-165.
- Carbonell, J., Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. *SIGIR 1998*.
- Lin, C.-Y. (2004). ROUGE: a package for automatic evaluation of summaries. *ACL Workshop Text Summarization Branches Out*. https://aclanthology.org/W04-1013/
- Mihalcea, R., Tarau, P. (2004). TextRank: bringing order into texts. *EMNLP 2004*. https://aclanthology.org/W04-3252/
- Erkan, G., Radev, D. R. (2004). LexRank: graph-based lexical centrality as salience in text summarization. *JAIR*, 22. https://arxiv.org/abs/1109.2128
- Radev, D. R., Jing, H., Styś, M., Tam, D. (2004). Centroid-based summarization of multiple documents. *Information Processing and Management*, 40(6).
- See, A., Liu, P. J., Manning, C. D. (2017). Get to the point: summarization with pointer-generator networks. *ACL 2017*. https://arxiv.org/abs/1704.04368
- Nallapati, R., Zhai, F., Zhou, B. (2017). SummaRuNNer: a recurrent neural network based sequence model for extractive summarization of documents. *AAAI 2017*. https://arxiv.org/abs/1611.04230
- Lewis, M. et al. (2020). BART: denoising sequence-to-sequence pre-training. *ACL 2020*. https://arxiv.org/abs/1910.13461
- Maynez, J., Narayan, S., Bohnet, B., McDonald, R. (2020). On faithfulness and factuality in abstractive summarization. *ACL 2020*. https://arxiv.org/abs/2005.00661
- Laban, P., Schnabel, T., Bennett, P. N., Hearst, M. A. (2022). SummaC: re-visiting NLI-based models for inconsistency detection in summarization. *TACL*, 10. https://arxiv.org/abs/2111.09525
