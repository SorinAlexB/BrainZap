# 13.5 Advanced RAG: reranking, hybrid search, chunking

> Track: **Deep** · Time: ~90 min · Prerequisites: [13.4 Retrieval-augmented generation](../04-retrieval-augmented-generation/README.md), [13.3 Embeddings and vector search](../03-embeddings-and-vector-search/README.md), [6.5 Logistic regression](../../06-classical-ml/05-logistic-regression/README.md), [6.7 Cross-validation and tuning](../../06-classical-ml/07-cross-validation-and-tuning/README.md)
>
> You will be able to: implement BM25, fuse rankings from different retrievers with reciprocal rank fusion, train and cross-validate a reranker on (query, chunk) pairs, measure nDCG, add context to chunks, rewrite follow-up questions, and judge which of these helps on your own data.

**Origin.** BM25 came out of the probabilistic relevance framework developed by Robertson, Spärck Jones and colleagues in the 1970s to 1990s; the "Okapi BM25" weighting was introduced at TREC-3 in 1994 ([Robertson and Zaragoza 2009](#references) give the history and derivation). Reciprocal rank fusion was proposed by Cormack, Clarke and Büttcher ([2009](#references)). Reranking retrieved passages with a BERT cross-encoder was shown by Nogueira and Cho ([2019](#references)). nDCG is due to Järvelin and Kekäläinen ([2002](#references)).

Chunk size and overlap were compared in chapter 13.4 (Step 7). This chapter adds the other chunking idea, contextual chunk headers (Step 5), together with BM25, rank fusion, reranking and query rewriting.

## Why this matters

Chapter 13.4 ended with a retrieval error: "dog" did not match "dogs". Real users make it worse. They misspell ("montly pass"), use other words than the documents ("pensioners" for "riders aged 65 and over"), and ask follow-ups that mean nothing alone ("And on buses?"). Every one of these lands as a retrieval error, and no generator can answer from a chunk it never sees. The techniques in this chapter fix specific failure types. Each also has a cost (latency, complexity, a model to train or call), and on a given dataset some of them do not help at all. The skill is to match techniques to failures you have measured.

## Intuition

A two-stage pipeline, like a job application process: a cheap screen over everyone, then careful interviews of a shortlist.

```mermaid
flowchart LR
  Q[query] --> RW[rewrite follow-up into standalone query]
  RW --> B[BM25: exact terms]
  RW --> C[character n-grams: typos, word forms]
  B --> F[reciprocal rank fusion]
  C --> F
  F --> S[shortlist: top 10]
  S --> RR[reranker: scores each query, chunk pair]
  RR --> T[top k into the prompt]
```

| Failure | Example | Technique |
| --- | --- | --- |
| Rare exact token missed or diluted | "N1 to N9", "$7.80", product codes | lexical retrieval (BM25) |
| Spelling and word forms | "montly", "refundd", "dogs" vs "dog" | character n-grams, stemming |
| Different words, same meaning | "pensioners" vs "aged 65 and over" | dense embeddings (chapter 13.3) |
| Retrievers disagree | each wins on different queries | fusion (RRF) |
| Right chunk is in the top 10, not the top 1 | ordering errors | a reranker |
| Chunk lacks the context that names its topic | "It is kept for 30 days." | contextual chunk headers |
| Question depends on the conversation | "And on buses?" | query rewriting |

## The idea, precisely

**BM25.** For a query q and a chunk d, with f(t, d) the count of term t in d, |d| the length of d in terms, avgdl the mean chunk length, N the number of chunks and n(t) the number containing t:

```text
score(q, d) = Σ_{t ∈ q} idf(t) · f(t,d)·(k1 + 1) / ( f(t,d) + k1·(1 − b + b·|d|/avgdl) )
idf(t)      = ln( 1 + (N − n(t) + 0.5) / (n(t) + 0.5) )
```

Two ideas over TF-IDF. **Saturation**: the term-frequency factor rises with f but levels off at k1 + 1, so the tenth repetition of "pass" adds little; k1 (often 1.2) sets how fast. **Length normalisation**: b ∈ [0, 1] (often 0.75) sets how much a long chunk is penalised for having more chances to contain a term; b = 0 ignores length. The idf above is the form Lucene uses; the classic Robertson–Spärck Jones form without the "1 +" becomes negative for terms in more than half the chunks.

**Reciprocal rank fusion.** Given rankings r₁, ..., r_m of the same chunks (rank 1 is best),

```text
RRF(d) = Σ_i 1 / (k + r_i(d)),    k = 60 in the original paper
```

It uses only ranks, so it can combine retrievers whose scores live on different scales (BM25 scores are unbounded, cosine scores lie in [−1, 1]). A large k flattens the difference between rank 1 and rank 5, so a chunk ranked fairly high by both retrievers beats one ranked first by one and last by the other.

**Rerankers.** A first-stage retriever (bi-encoder or BM25) scores query and chunk *separately* so that chunk vectors can be precomputed and searched fast. A **cross-encoder** reads the query and the chunk *together*, so it can model interactions such as "the query's two key terms are next to each other in this chunk". It is too slow for the whole corpus but fine for a shortlist of 10 to 100. Trained pointwise, a reranker is a classifier P(relevant | query, chunk), and sorting by its score reorders the shortlist. Here we train a logistic regression on a handful of pair features; a real cross-encoder is a Transformer fine-tuned on many labelled pairs, but the training and evaluation protocol are the same.

**nDCG@k.** With graded relevance rel_i of the item at rank i,

```text
DCG@k  = Σ_{i=1..k} rel_i / log₂(i + 1)
nDCG@k = DCG@k / (DCG@k of the ideal ordering)
```

It rewards relevant items near the top, discounting by the logarithm of the rank, and it handles several relevant items with different grades. With one relevant item at rank 2, nDCG@3 = (1/log₂3)/1 = 0.631.

**Average precision and MAP.** Precision@k is the share of the top k that is relevant. It ignores the order inside the top k, and it cannot tell a system that finds the relevant item at rank 1 from one that finds it at rank 3 (both have precision@3 = 1/3). *Average precision* (AP) of one query takes the precision at the rank of every relevant item, and averages over the number of relevant items:

```text
AP = (1 / R) Σ_{i : item i is relevant} precision@i          R = number of relevant items
```

Relevant items that are never retrieved contribute precision 0 to the sum (R still counts them), so a ranking that leaves some out is penalised. *Mean average precision* (MAP) is the mean of AP over queries. With one relevant item per query, AP equals the reciprocal rank and MAP equals MRR. With several relevant items MAP rewards putting *all* of them early, which MRR (first hit only) does not, and unlike nDCG it uses binary relevance and no log discount: the penalty for a late item is exactly the drop in precision at its rank.

**Multi-step retrieval.** A single query fits a single information need. Three common patterns go beyond it, and all three are decisions about *what to retrieve*, made before the generator sees anything:

- **Multi-query.** A compound question ("what does a monthly pass cost and how long is lost property kept?") has two needs; one query of two topics ranks the chunks of the more wordy topic first and can leave the other out. Split it into sub-queries (an LLM does this, or rules for simple cases), retrieve for each, and fuse the rankings with RRF. A *no-retrieval branch* is also needed: a greeting or "what is 12 × 7?" should be answered without a search that returns noise.
- **Multi-hop.** Sometimes the second query depends on the *answer* to the first: "how many parking spaces do the stations on the Harbour line have?" first needs the list of stations (hop 1), then one lookup per station (hop 2). No single query can contain what only the first answer reveals. The cost is one retrieval per hop and the risk that a hop-1 error propagates.
- **Routing.** With several indexes (an HR policy, a customer-orders knowledge base, a code repository) a *router* chooses which to search, by keywords, a classifier or an LLM. Routing cuts the search cost and keeps chunks from the wrong corpus out of the prompt; its failure mode is a wrong route, which loses the answer entirely, whereas a merged index would have found it.

**Evaluate a trained reranker honestly.** The reranker learns from labelled queries, so scoring it on those same queries overstates it. Use k-fold cross-validation over *queries* (chapter 6.7): train on 4/5 of the queries, score the held-out fifth, rotate.

**Noise.** With 30 queries, a hit@1 of 0.8 has a standard error of √(0.8·0.2/30) ≈ 0.07. Differences of one or two queries are not evidence; read the per-query table and compare methods on the same queries (chapter 13.1).

## Build it

The code lives in [`src/advanced_rag.py`](src/advanced_rag.py). The corpus is the fictional rider handbook from chapter 13.4 (30 paragraphs), with 30 harder queries in [`data/queries.json`](data/queries.json), each tagged `exact` (uses the handbook's words), `paraphrase` (uses other words) or `typo`.

### Step 1: BM25 by hand and in code

Start with a toy collection where you can check the numbers.

```python
import math
import numpy as np
from advanced_rag import (BM25, CONVERSATIONS, CharNgramRetriever, Chunk, LearnedReranker,
                          evaluate_ranker, load_chunks, load_queries, ndcg_at_k,
                          reciprocal_rank_fusion, relevance, rewrite_followup, terms)

toy = [Chunk("a", "a", "", "pass pass pass price"), Chunk("b", "b", "", "pass bike"),
       Chunk("c", "c", "", "bike rack holds two bikes")]
bm = BM25(toy, k1=1.2, b=0.75)
print("terms of c:", terms(toy[2].text))
print("idf:", {t: round(v, 3) for t, v in sorted(bm.idf.items())})
print("scores for 'pass':", np.round(bm.scores("pass"), 3))
```

Expected output:

```text
terms of c: ['bike', 'rack', 'hold', 'two', 'bike']
idf: {'bike': 0.47, 'hold': 0.981, 'pass': 0.47, 'price': 0.981, 'rack': 0.981, 'two': 0.981}
scores for 'pass': [0.724 0.577 0.   ]
```

Check chunk b by hand. "pass" occurs in n = 2 of N = 3 chunks: idf = ln(1 + 1.5/2.5) = ln 1.6 = 0.470. Lengths are 4, 2 and 5 terms, so avgdl = 11/3 and the length factor for b is 1 − 0.75 + 0.75·2/(11/3) = 0.659. With f = 1: 0.470 · 2.2 / (1 + 1.2·0.659) = 0.577. Chunk a says "pass" three times, yet scores only 0.724, about 1.25 times chunk b rather than three times: saturation, plus a penalty for being longer than average.

### Step 1b: precision, average precision and MAP

Two toy systems each retrieve one relevant item in their top 3, at rank 1 and at rank 3. Their precision@3 is the same; average precision tells them apart. A second query has two relevant items:

```python
from sklearn.metrics import average_precision_score
from advanced_rag import average_precision, mean_average_precision, precision_at_k

early, late = [1, 0, 0, 0, 0], [0, 0, 1, 0, 0]               # one relevant item, ranked 1st or 3rd
print("precision@3:", round(precision_at_k(early, 3), 3), round(precision_at_k(late, 3), 3))
print("average precision:", round(average_precision(early), 3), round(average_precision(late), 3), "(= reciprocal ranks 1 and 1/3)")

two = [1, 0, 1, 0, 0]                                         # relevant items at ranks 1 and 3
print("two relevant at ranks 1 and 3: AP =", round(average_precision(two), 3), "= (1/1 + 2/3) / 2 =", round((1 + 2 / 3) / 2, 3))
print("MAP over the three one-query systems:", round(mean_average_precision([early, late, two]), 3))
print("agrees with scikit-learn:", all(abs(average_precision(r) - average_precision_score(r, [5, 4, 3, 2, 1])) < 1e-12
                                       for r in (early, late, two)))
```

```text
precision@3: 0.333 0.333
average precision: 1.0 0.333 (= reciprocal ranks 1 and 1/3)
two relevant at ranks 1 and 3: AP = 0.833 = (1/1 + 2/3) / 2 = 0.833
MAP over the three one-query systems: 0.722
agrees with scikit-learn: True
```

The first line is the reason precision@k alone is a poor ranking metric: both systems score 0.333. AP is 1 for the system that ranks the item first and 0.333 for the other. For the two-item query, AP is (1/1 + 2/3) / 2 = 0.833: precision is 1 at rank 1 and 2/3 at rank 3. In our evaluation every chunk is ranked, so every relevant chunk appears in the list; if you evaluate only a top-k list, relevant items outside it must still be counted in R, or AP is overstated. scikit-learn's `average_precision_score` computes the same quantity from scores.

### Step 2: four retrievers on the hard queries

```python
chunks = load_chunks(header="title")
queries = load_queries()
bm25 = BM25(chunks)
chars = CharNgramRetriever(chunks)
hybrid = lambda q: reciprocal_rank_fusion([bm25.rank(q), chars.rank(q)])

from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer()
M = vec.fit_transform([c.text for c in chunks])
tfidf = lambda q: list(np.argsort(-(M @ vec.transform([q]).T).toarray().ravel(), kind="stable"))

systems = {"TF-IDF (13.4)": tfidf, "BM25": bm25.rank, "char n-grams": chars.rank, "RRF hybrid": hybrid}
for name, rank_fn in systems.items():
    m = evaluate_ranker(rank_fn, chunks, queries, k=3)
    print(f"{name:14}", {k: round(v, 3) for k, v in m.items()})
```

Expected output:

```text
TF-IDF (13.4)  {'hit@1': 0.8, 'hit@3': 0.9, 'mrr': 0.86, 'ndcg@3': 0.856, 'map': 0.854}
BM25           {'hit@1': 0.633, 'hit@3': 0.967, 'mrr': 0.803, 'ndcg@3': 0.841, 'map': 0.797}
char n-grams   {'hit@1': 0.9, 'hit@3': 0.967, 'mrr': 0.942, 'ndcg@3': 0.929, 'map': 0.933}
RRF hybrid     {'hit@1': 0.733, 'hit@3': 0.967, 'mrr': 0.851, 'ndcg@3': 0.863, 'map': 0.843}
```

MAP is a little below MRR for every retriever: when several chunks contain the gold phrase, MRR looks only at the first of them and MAP also penalises the later ones. Read the table carefully, because it is not the textbook story. BM25 gets the right chunk into the top 3 more often than TF-IDF (0.967 against 0.9) but into first place less often. The character n-gram retriever is best or tied on every metric here. Fusion helps BM25 but does *not* beat the character retriever alone: RRF weights both inputs equally, so when one retriever is clearly stronger on this data, averaging in the weaker one costs top-1 accuracy. With 30 queries, the gap between 0.733 and 0.9 is five queries; look at which ones.

### Step 3: which queries does each retriever miss?

```python
def first_rank(rank_fn, q):
    rel = relevance(chunks, q)
    return [rel[i] for i in rank_fn(q["q"])].index(1) + 1

print(f"{'kind':10} {'BM25':>4} {'char':>4} {'RRF':>4}  query")
for q in queries:
    r = [first_rank(f, q) for f in (bm25.rank, chars.rank, hybrid)]
    if max(r) > 1:
        print(f"{q['kind']:10} {r[0]:>4} {r[1]:>4} {r[2]:>4}  {q['q']}")
```

Expected output:

```text
kind       BM25 char  RRF  query
paraphrase    2    1    1  price of one adult ticket
paraphrase    2    1    2  forgot to tap out at the gate, what am I charged
paraphrase   13    1    5  full size bicycles on trains at rush hour
paraphrase    2    1    1  can I bring an electric scooter
typo          2    1    2  escooter folded allowed?
exact         2    1    1  N1 to N9 frequency on Saturday
paraphrase    2    2    2  what time is the last train
paraphrase    2    1    2  where do night buses depart from
paraphrase    2    2    2  wheelchair access stations count
exact         2    4    3  can I put a monthly pass on my contactless bank card
paraphrase    2    1    2  share my pass with my partner
```

Most misses are paraphrases, and the reasons differ. "Full size bicycles on trains at rush hour" has only one word in common with the answer chunk ("Full-size bikes are allowed on trains..."), namely "trains": "bicycles" is not "bikes", and our tokenizer keeps "full-size" as one term, so "full" and "size" do not match it. BM25 ranks the chunk 13th. The character n-gram retriever shares the pieces of "full-size" and ranks it first. Both retrievers still fail on other paraphrases, in different places. The real fix for "pensioners" or "rush hour" is a dense embedding model trained on large data. The toy co-occurrence embedder of chapter 13.3 is too small for this handbook, and no downloadable model runs in this book, so the hybrid here fuses two lexical retrievers (word-level BM25 and character n-grams). The canonical hybrid is sparse plus dense; the fusion code is the same: add the dense ranking to the list passed to `reciprocal_rank_fusion`.

### Step 4: rerank the shortlist, with cross-validation

The reranker looks at each (query, chunk) pair from the hybrid's top 10: the two retrievers' normalised scores, the first-stage rank, how much of the query's idf mass the chunk covers, how many query bigrams it contains, and how close together the matched terms sit. Logistic regression learns how to weigh them. We train on four fifths of the queries and score the held-out fifth.

```python
def cross_validated_rerank(queries, first_stage, folds=5, depth=10):
    ranks = []
    for f in range(folds):
        train = [q for i, q in enumerate(queries) if i % folds != f]
        test = [q for i, q in enumerate(queries) if i % folds == f]
        rr = LearnedReranker(bm25, chars).fit(train, first_stage, depth=depth)
        for q in test:
            cands = first_stage(q["q"])
            order = rr.rerank(q["q"], cands[:depth]) + cands[depth:]
            rel = relevance(chunks, q)
            ranks.append([rel[i] for i in order].index(1) + 1)
    ranks = np.array(ranks)
    return {"hit@1": float(np.mean(ranks == 1)), "hit@3": float(np.mean(ranks <= 3)),
            "mrr": float(np.mean(1 / ranks))}

print("hybrid + reranker (5-fold CV):", {k: round(v, 3) for k, v in cross_validated_rerank(queries, hybrid).items()})
leaky = LearnedReranker(bm25, chars).fit(queries, hybrid)
in_sample = evaluate_ranker(lambda q: leaky.rerank(q, hybrid(q)[:10]) + hybrid(q)[10:], chunks, queries)
print("same reranker scored on its training queries:", round(in_sample["hit@1"], 3))
```

Expected output:

```text
hybrid + reranker (5-fold CV): {'hit@1': 0.8, 'hit@3': 1.0, 'mrr': 0.9}
same reranker scored on its training queries: 0.8
```

The reranker lifts the hybrid from 0.733 to 0.8 hit@1 and puts the answer in the top 3 for every query. Scored on its own training queries the same reranker also reaches 0.8: with 6 features and 30 queries it has little room to overfit, so here the in-sample number happens to agree with the cross-validated one. That is a property of this small setting, not a reason to skip cross-validation. It still does not beat the character retriever's 0.9 hit@1 on this set. A reranker earns its cost when the first stage gets the right chunk into the shortlist but not to the top. With a real cross-encoder trained on millions of pairs, that gap is usually large; check it on your data before paying the latency.

### Step 5: give chunks their context

A paragraph such as "Lost property is kept for 30 days..." is clear. "Phones and wallets are kept for the same period" is not, on its own. Prefixing each chunk with its section title, or with the section's first sentence, puts that context into the index. (A richer version asks an LLM to write a sentence situating each chunk in its document before indexing it.)

```python
for header in ["none", "title", "context"]:
    cs = load_chunks(header=header)
    b, c = BM25(cs), CharNgramRetriever(cs)
    m = evaluate_ranker(lambda q: reciprocal_rank_fusion([b.rank(q), c.rank(q)]), cs, queries)
    print(f"{header:8}", {k: round(v, 3) for k, v in m.items()})
```

Expected output:

```text
none     {'hit@1': 0.733, 'hit@3': 0.933, 'mrr': 0.843, 'ndcg@3': 0.842, 'map': 0.834}
title    {'hit@1': 0.733, 'hit@3': 0.967, 'mrr': 0.851, 'ndcg@3': 0.863, 'map': 0.843}
context  {'hit@1': 0.767, 'hit@3': 0.967, 'mrr': 0.867, 'ndcg@3': 0.865, 'map': 0.845}
```

Small, consistent gains: one query more in the top 3 with titles, one more at the top with the extra context. On a corpus of short, self-contained paragraphs there is little missing context to add. On long documents split into many chunks (contracts, manuals, code), headers matter more.

### Step 6: rewrite follow-up questions

```python
def hit_rank(text, gold):
    rel = relevance(chunks, {"answer": gold})
    return [rel[i] for i in hybrid(text)].index(1) + 1

print(f"{'alone':>5} {'concat':>6} {'rewrite':>7}  rewritten query")
totals = np.zeros(3)
for prev, follow, gold in CONVERSATIONS:
    rewritten = rewrite_followup([prev], follow)
    r = [hit_rank(follow, gold), hit_rank(prev + " " + follow, gold), hit_rank(rewritten, gold)]
    totals += [x == 1 for x in r]
    print(f"{r[0]:>5} {r[1]:>6} {r[2]:>7}  {rewritten}")
print("hit@1:", totals / len(CONVERSATIONS))
```

Expected output:

```text
alone concat rewrite  rewritten query
    2      1       1  Is it allowed if folded bring e-scooter train
    2      2       2  And on buses dogs need muzzle trains
    2      1       1  And the monthly one weekly pass
    1      3       3  What is the fee long lost property kept
    2      1       1  How many per adult young children travel free
   11      2       2  And for buses compensation train late
    1      1       1  And on other nights often buses run Fridays
    2      1       1  Is there a fee money back unused pass
hit@1: [0.25  0.625 0.625]
```

Alone, follow-ups find the right chunk first only a quarter of the time ("And for buses?" ranks it 11th). Adding the previous question raises that to 5 of 8. Our rule-based rewriter (a stand-in for an LLM asked to "rewrite the last question so it stands alone") adds the previous question's content words and does exactly as well as plain concatenation here. One case gets worse with either: "What is the fee?" was fine alone and the extra words about how long property is kept pull in a different paragraph. A real LLM rewriter would write "What is the fee to collect lost property?", keeping the topic and dropping the irrelevant part.

### Step 7: multi-query, multi-hop and routed retrieval

The decomposer, the entity extractor and the router in [`src/rag_multistep.py`](src/rag_multistep.py) are rule-based stand-ins for LLM calls; everything else (BM25, RRF, the metrics) is the real code from above. **Answer recall** is the share of the gold phrases that appear in the retrieved chunks.

**(a) Multi-query.** Eight compound questions about the transit handbook, each needing two facts from different paragraphs. The context budget is two chunks, equal for both strategies: single-shot takes the top 2 of the full question; multi-query decomposes, retrieves per sub-query, fuses with RRF, and keeps 2.

```python
from advanced_rag import BM25, load_chunks, normalize
from rag_multistep import (COMPOUND, ROUTE_QUESTIONS, KeywordRouter, answer_recall, decompose, make_station_corpus,
                           multi_hop_retrieve, multi_query_retrieve, route_chunks, route_needs_retrieval)

hb_chunks = load_chunks(header="title")
hb = BM25(hb_chunks)
print(decompose("How much is a weekly pass and a monthly pass?"))
print(decompose("How often do night buses run on Friday nights and on other nights?"))
print("needs retrieval?", {q: route_needs_retrieval(q) for q in ["Hello there", "What is 12 * 7?", "How much is a weekly pass?"]})
for budget in [2, 3, 4]:
    single = np.mean([answer_recall(hb_chunks, hb.rank(q)[:budget], gold) for q, gold in COMPOUND])
    multi = np.mean([answer_recall(hb_chunks, multi_query_retrieve(hb, q, budget=budget, per_query=budget), gold) for q, gold in COMPOUND])
    print(f"context budget {budget} chunks: answer recall single-shot {single:.3f}, multi-query {multi:.3f}")
```

```text
['How much is a weekly pass?', 'How much is a monthly pass?']
['How often do night buses run on Friday nights?', 'How often do night buses run on other nights?']
needs retrieval? {'Hello there': False, 'What is 12 * 7?': False, 'How much is a weekly pass?': True}
context budget 2 chunks: answer recall single-shot 0.812, multi-query 0.938
context budget 3 chunks: answer recall single-shot 0.938, multi-query 0.938
context budget 4 chunks: answer recall single-shot 1.000, multi-query 1.000
```

At the tightest budget multi-query finds both facts more often (0.94 against 0.81); with room for four chunks the single query catches up because the chunks of both topics fit. So multi-query buys *context efficiency*, which matters when the generator's context is limited or when distractors hurt it. It also costs an extra LLM call to decompose, and a bad decomposition (splitting "65 and over") is a new failure.

**(b) Multi-hop.** A synthetic transport corpus: each of 6 lines has a document listing its three stations, and each station has its own document with its parking spaces, *without* naming the line. The question names only the line and asks for the parking spaces. Single-shot retrieval (4 chunks) sees the line document and unrelated chunks; multi-hop reads the stations off the line document and queries each one:

```python
st_chunks, st_questions = make_station_corpus()
st = BM25(st_chunks)
q = st_questions[0]
ids, calls = multi_hop_retrieve(st, st_chunks, q["q"])
print(q["q"])
print("hop 1:", st_chunks[ids[0]].text)
print("hop 2 queries issued:", calls - 1, "->", [st_chunks[i].text.split(" station")[0] for i in ids[1:]])
single = np.mean([answer_recall(st_chunks, st.rank(x["q"])[:4], x["gold"]) for x in st_questions])
multi = np.mean([answer_recall(st_chunks, multi_hop_retrieve(st, st_chunks, x["q"])[0], x["gold"]) for x in st_questions])
print(f"answer recall over {len(st_questions)} questions: single-shot (4 chunks) {single:.2f}, multi-hop ({calls} retrievals, {calls} chunks) {multi:.2f}")
```

```text
How many parking spaces do the stations on the Harbour line have?
hop 1: The Harbour line serves Dockside, Marlow and Quay Street.
hop 2 queries issued: 3 -> ['Dockside', 'Marlow', 'Quay Street']
answer recall over 6 questions: single-shot (4 chunks) 0.00, multi-hop (4 retrievals, 4 chunks) 1.00
```

**(c) Routing.** Two corpora, an HR policy (12 short documents) and a customer-orders knowledge base (13), each with two or three distractor documents that share key words with the other corpus ("expense claim form", "shipping", "leave request form"). 36 questions with a gold phrase; the last eight are *contested*: the other corpus holds a document with the same key words. The router scores each corpus by the idf-like weight of the question's words in it, built from the corpora's own text with no labelled questions. We compare the merged index with routed retrieval on three things: routing accuracy, hit@1, and the *purity* of the top 2 (the share of the two retrieved chunks that come from the right corpus), which is what the generator would read.

```python
rc, corpus = route_chunks()
merged_index = BM25(rc)
router = KeywordRouter(rc, corpus)

def contains(ids, gold):
    return normalize(gold) in normalize(" ".join(rc[i].text for i in ids))

acc = np.mean([router.route(q) == c for q, c, _ in ROUTE_QUESTIONS])
print(f"{len(ROUTE_QUESTIONS)} questions; routing accuracy {acc:.3f}")
rows = {"merged index": lambda q: merged_index.rank(q),
        "routed": lambda q: [i for i in merged_index.rank(q) if corpus[i] == router.route(q)],
        "oracle route": None}
print(f"{'strategy':<14}{'hit@1':>7}{'purity of top 2':>17}{'documents searched':>20}")
for name, rank in rows.items():
    if name == "oracle route":
        hit = np.mean([contains([i for i in merged_index.rank(q) if corpus[i] == c][:1], g) for q, c, g in ROUTE_QUESTIONS])
        pure = np.mean([np.mean([corpus[i] == c for i in [j for j in merged_index.rank(q) if corpus[j] == c][:2]]) for q, c, g in ROUTE_QUESTIONS])
        searched = np.mean([sum(x == c for x in corpus) for q, c, g in ROUTE_QUESTIONS])
    else:
        hit = np.mean([contains(rank(q)[:1], g) for q, c, g in ROUTE_QUESTIONS])
        pure = np.mean([np.mean([corpus[i] == c for i in rank(q)[:2]]) for q, c, g in ROUTE_QUESTIONS])
        searched = len(rc) if name == "merged index" else np.mean([sum(x == router.route(q) for x in corpus) for q, c, g in ROUTE_QUESTIONS])
    print(f"{name:<14}{hit:>7.3f}{pure:>17.3f}{searched:>20.1f}")
```

```text
36 questions; routing accuracy 1.000
strategy        hit@1  purity of top 2  documents searched
merged index    1.000            0.806                25.0
routed          1.000            1.000                12.5
oracle route    1.000            1.000                12.5
```

On these questions the merged index already puts the right chunk first (hit@1 is 1.0 for all three), because BM25 is sharp on the specific words. What routing changes is the *rest of the context*: with the merged index a fifth of the top-2 chunks come from the wrong corpus (on contested questions a distractor document that sounds right), and the generator must work out which to trust. Routed retrieval gives a clean context from about half the documents. The cost is router errors: here the keyword router is right every time, but a question like "Where do I submit this?" has no keyword to route on, and a wrong route returns chunks that cannot contain the answer. Measure routing accuracy separately, and fall back to the merged index when the router is unsure.

### Step 8: the inverted index behind term-based retrieval

`BM25.scores` in Step 1 loops over the whole collection for each query term. A search engine does not: it stores, for each term, a **postings list** of the chunks that contain it and the term's count there, and a query reads only the lists of its own terms. [`src/inverted_index.py`](src/inverted_index.py) builds that structure and scores BM25 by walking the postings.

```python
from inverted_index import InvertedIndex, dense_matches_inverted

index = InvertedIndex(hb_chunks)
print("chunks:", len(hb_chunks), " terms:", len(index.postings), " postings stored:", index.size_in_postings())
print("postings of 'pass':", index.postings[terms("pass")[0]][:4], "...")
for query in ["monthly pass price", "lost property", "bike rack on trains"]:
    top, touched, read = index.search(query, k=3)
    same = dense_matches_inverted(hb, index, query)
    print(f"{query!r:24} touched {len(touched):2d} of {len(hb_chunks)} chunks, read {read:2d} postings; same scores as the dense scorer: {same}; top {top[:3]}")
```

Expected output:

```text
chunks: 30  terms: 264  postings stored: 466
postings of 'pass': [(3, 4), (4, 3), (5, 3), (6, 1)] ...
'monthly pass price'     touched  6 of 30 chunks, read  8 postings; same scores as the dense scorer: True; top [5, 3, 4]
'lost property'          touched  3 of 30 chunks, read  6 postings; same scores as the dense scorer: True; top [16, 15, 17]
'bike rack on trains'    touched 10 of 30 chunks, read 13 postings; same scores as the dense scorer: True; top [10, 9, 11]
```

The two scorers agree on every chunk, because they compute the same formula; the inverted index just skips the chunks with no query term, whose score is zero anyway. On 30 chunks the saving is small. With millions of chunks and queries of three or four terms it is the difference between reading the whole collection and reading a few lists, and the lists are stored sorted so that real engines can also stop early. Rare terms have short lists and high idf; very common terms have long lists and low idf, which is why dropping stop words saves both space and time. Dense vectors have no such structure, which is why they need the approximate indexes of [13.3](../03-embeddings-and-vector-search/README.md).

### Step 9: retrieval over tables, with text-to-SQL

Not everything you want to ask lives in paragraphs. Questions such as "how many riders have an annual pass" are answered by counting rows, and an embedding of the question cannot do that. The usual design is to let a model write a SQL query, run it, and answer from the rows. [`src/text_to_sql.py`](src/text_to_sql.py) builds a SQLite database with three tables (riders, trips, fines), a stand-in model that writes SQL for twelve questions and gets some of them wrong on purpose, and the pieces around it.

Schema selection comes first. Real databases have hundreds of tables, so the prompt cannot show them all; we describe each table and column in a sentence and retrieve the best descriptions with the BM25 of Step 1.

```python
from text_to_sql import (QUESTIONS, SCHEMA_DOCS, WRITE_QUESTION, FakeSQLModel, answer_from_rows, evaluate_text_to_sql,
                         is_read_only, make_database, render_prompt, run_sql, same_result, schema_chunks, select_schema)

con = make_database()
schema_index = BM25(schema_chunks())
for q in QUESTIONS[:3] + QUESTIONS[8:9]:
    print(f"{q:55s} -> {select_schema(q, schema_index)}")
q = "How many fines are unpaid?"
print(render_prompt(q, select_schema(q, schema_index)))
sql = FakeSQLModel(error_rate=0.0)(render_prompt(q, select_schema(q, schema_index)))
status, rows = run_sql(con, sql)
print(sql, "->", status, rows, "->", answer_from_rows(q, rows))
```

Expected output:

```text
How many riders have an annual pass?                    -> ['riders', 'fines']
What is the total distance travelled by rider 3?        -> ['trips', 'fines']
Which home station has the most riders?                 -> ['riders', 'fines']
Which rider travelled the most kilometres?              -> ['fines', 'trips']
Schema:
Table fines: penalty charges for travelling without a valid fare. Columns: id, rider_id, amount in dollars, paid (1 if paid, 0 if unpaid).
Table riders: one row per rider. Columns: id, name, pass_type (monthly, annual or none), home_station, joined (date the rider signed up).
Question: How many fines are unpaid?
SQL:
SELECT COUNT(*) FROM fines WHERE paid = 0 -> ok [(15,)] -> 15
```

The first three selections contain the table the question needs, plus `fines` as an extra that only costs prompt space. The fourth ("which rider travelled the most kilometres") misses `riders`: the word "rider" appears in all three descriptions and so carries almost no weight, while "travelled" matches `trips` and `fines` and decides the ranking. That is the ordinary failure of term matching on short descriptions, and the reason to write descriptions in the words users use, or to add example questions to them. The prompt then holds only the selected descriptions, so the model has less to read and less to get confused by.

Now the evaluation. A query that runs is not a query that is right, and two correct queries can be written differently, so we compare the rows the query returns with the rows of the reference query ("execution accuracy"), and report string equality next to it to see why it is the wrong test.

```python
model = FakeSQLModel(error_rate=0.45)
everything = lambda q: list(SCHEMA_DOCS)
chosen = lambda q: select_schema(q, schema_index)
top1 = lambda q: select_schema(q, schema_index, k=1)
print(f"{'schema shown':26s} {'query runs':>10s} {'execution accuracy':>19s} {'same SQL string':>16s}")
for name, fn, m in [("all tables", everything, model), ("two best tables", chosen, model), ("best table only", top1, model),
                    ("two best, perfect model", chosen, FakeSQLModel(error_rate=0.0))]:
    r = evaluate_text_to_sql(con, m, fn)
    print(f"{name:26s} {r['runs']:>10.2f} {r['execution_accuracy']:>19.2f} {r['string_match']:>16.2f}")
```

Expected output:

```text
schema shown               query runs  execution accuracy  same SQL string
all tables                       0.92                0.67             0.58
two best tables                  0.83                0.67             0.58
best table only                  0.58                0.42             0.42
two best, perfect model          0.92                0.92             0.67
```

Three things show. Showing every table works about as well as selecting two here because the schema is tiny; with hundreds of tables only the selected version fits. Showing one table breaks the questions that need a join. And the string comparison undercounts a model that writes `COUNT(1)` for `COUNT(*)`: the last row has no wrong answers except for the schema miss, yet only two thirds of its strings match the reference. Execution accuracy also catches the queries that run but return the wrong rows, such as `paid = 'no'` where the column holds 0 and 1, which a "did it run" check would pass.

Last, the guard. The model is writing code that will run against your data, so run it with the least privilege you can: allow only a single `SELECT`, and open the connection in a mode that cannot write.

```python
for text in ["SELECT COUNT(*) FROM fines", "SELECT 1; DROP TABLE fines", "DELETE FROM fines WHERE paid = 1", "WITH x AS (SELECT 1) SELECT * FROM x"]:
    print(f"{text:42s} allowed: {is_read_only(text)}")
bad_sql = FakeSQLModel()(render_prompt(WRITE_QUESTION, list(SCHEMA_DOCS)))
print(bad_sql, "->", run_sql(con, bad_sql)[0], "; fines still there:", con.execute("SELECT COUNT(*) FROM fines").fetchone()[0])
con.execute("PRAGMA query_only = ON")
try:
    con.execute("DELETE FROM fines")
except Exception as e:
    print("even a missed pattern cannot write:", type(e).__name__, e)
```

Expected output:

```text
SELECT COUNT(*) FROM fines                 allowed: True
SELECT 1; DROP TABLE fines                 allowed: False
DELETE FROM fines WHERE paid = 1           allowed: False
WITH x AS (SELECT 1) SELECT * FROM x       allowed: True
DELETE FROM fines WHERE paid = 1 -> blocked ; fines still there: 30
even a missed pattern cannot write: OperationalError attempt to write a readonly database
```

The text check stops the obvious cases and the read-only connection stops the rest; the real defence is a database account that has no write permission at all. Other risks are specific to this design: a question can contain instructions aimed at the model ([13.12](../12-guardrails/README.md)), a query can be slow enough to hurt the database (set a time limit and a row limit), and the rows can contain personal data the asker should not see (apply the access rules of the person asking, not of the service).

## Use it

Search engines such as Elasticsearch and OpenSearch use BM25 as their default text scoring and offer hybrid queries with RRF; several vector databases offer the same (as of 2026). The `rank_bm25` package gives a quick BM25 in Python. Cross-encoder rerankers are available as open models through sentence-transformers and as hosted reranking APIs. These are optional and need downloads or keys:

```python
# no-run
from rank_bm25 import BM25Okapi                                # pip install rank-bm25
bm = BM25Okapi([terms(c.text) for c in chunks], k1=1.2, b=0.75)  # note: its idf variant differs from Lucene's
print(bm.get_scores(terms("montly pass price")))

from sentence_transformers import CrossEncoder                # pip install sentence-transformers
reranker = CrossEncoder("<a cross-encoder reranking model from the Hugging Face hub>")
cands = hybrid("montly pass price")[:20]
scores = reranker.predict([("montly pass price", chunks[i].text) for i in cands])
reranked = [cands[j] for j in np.argsort(-scores)]
```

Other techniques you will meet: **HyDE** ([Gao et al. 2023](#references)) has an LLM write a hypothetical answer and retrieves with that text instead of the question, which helps when questions and documents are phrased very differently. **Multi-query retrieval** asks an LLM for several rephrasings (or the parts of a compound question, as in Step 7) and fuses their rankings with RRF. **Parent-document retrieval** searches small chunks but sends the larger section containing the match to the generator. All of them are evaluated exactly as above: per query, against labels, on held-out data.

## Common mistakes

- **Adding techniques without measuring each one.** Fusion lowered hit@1 against the best single retriever here. Add one component at a time and keep it only if it helps on held-out queries.
- **Training a reranker and scoring it on the same queries.** In-sample results are optimistic. Cross-validate by query, never by (query, chunk) pair, or the same query leaks into train and test.
- **Reranking a shortlist that does not contain the answer.** A reranker can only reorder. Measure hit@depth of the first stage before tuning the reranker.
- **Reading small differences as wins.** With 30 queries one query is 3.3 points. Compare methods on the same queries and look at which queries changed.
- **Letting a model write SQL with write access.** Run it under a read-only account, allow one SELECT, and add time and row limits.
- **Judging text-to-SQL by whether the query ran or matches a string.** Compare the returned rows with those of a reference query.
- **Forgetting the conversation.** Retrieval on a bare follow-up often fails. Rewrite or add context before retrieving, and include multi-turn cases in the eval set.

## Summary

- BM25 improves TF-IDF with term-frequency saturation (k1) and length normalisation (b); its idf here is Lucene's non-negative form.
- Reciprocal rank fusion, Σ 1/(60 + rank), combines retrievers with incomparable scores; it helps most when the retrievers are comparably good and fail on different queries.
- A reranker scores (query, chunk) pairs jointly on a shortlist; train it on labelled pairs and cross-validate by query.
- nDCG@k discounts relevance by log₂(rank + 1) and normalises by the ideal ordering.
- Contextual chunk headers and query rewriting fix specific failures; on this small corpus one technique (character n-grams) beat the full stack, which is why every component must be measured.

- An inverted index stores a postings list per term and scores BM25 by reading only the lists of the query's terms; it matches the dense scorer exactly.
- For questions about rows, retrieve the schema (BM25 over table descriptions), let a model write SQL, run it read-only and score by execution accuracy, not by whether it ran or by string equality.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389. https://doi.org/10.1561/1500000019
- Cormack, G. V., Clarke, C. L. A., Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*, 758–759. https://doi.org/10.1145/1571941.1572114
- Nogueira, R., Cho, K. (2019). Passage Re-ranking with BERT. arXiv:1901.04085. https://arxiv.org/abs/1901.04085
- Järvelin, K., Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems*, 20(4), 422–446. https://doi.org/10.1145/582415.582418
- Gao, L., Ma, X., Lin, J., Callan, J. (2023). Precise Zero-Shot Dense Retrieval without Relevance Labels. *ACL*. https://arxiv.org/abs/2212.10496
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6, sections "Combining retrieval algorithms" and "Retrieval Optimization".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 8, sections on reranking and retrieval evaluation.
