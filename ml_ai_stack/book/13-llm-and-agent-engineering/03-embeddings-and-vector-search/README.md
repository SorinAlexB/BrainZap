# 13.3 Embeddings and vector search

> Track: **Core** · Time: ~80 min · Prerequisites: [2.6 Norms, inner products, and projections](../../02-math-foundations/06-norms-inner-products-projections/README.md), [2.8 Singular value decomposition](../../02-math-foundations/08-singular-value-decomposition/README.md), [6.8 k-nearest neighbors](../../06-classical-ml/08-k-nearest-neighbors/README.md), [6.14 Clustering](../../06-classical-ml/14-clustering/README.md)
>
> You will be able to: turn text into vectors two ways (sparse TF-IDF and small dense embeddings), rank by cosine similarity, build an inverted-file (IVF) index, and measure the speed-recall trade-off of approximate search against exact search.

**Origin.** Representing documents as vectors and ranking them by the cosine of the angle to a query vector is the vector space model of Salton, Wong and Yang ([1975](#references)). Weighting terms by inverse document frequency comes from Spärck Jones ([1972](#references)). The idea that words used in similar contexts have similar meanings, which dense embeddings exploit, is usually traced to Harris ([1954](#references)). Inverted files over cluster ids were used for visual search by Sivic and Zisserman ([2003](#references)); probing only the `nprobe` nearest coarse clusters, the IVF index used here, is from Jégou, Douze and Schmid ([2011](#references)); graph-based search with hierarchical navigable small worlds (HNSW) is due to Malkov and Yashunin ([2020](#references)).

## Why this matters

Retrieval-augmented generation (chapter 13.4), semantic search, recommendations, deduplication and long-term memory for agents (chapter 13.8) all reduce to one operation: given a query, find the stored items most similar to it. You need a way to turn items into vectors so that "similar" becomes "close", and a way to find the closest vectors among millions in milliseconds. Get the first wrong and the right document never comes back, however good your LLM is. Get the second wrong and either latency explodes or recall silently drops.

## Intuition

An **embedding** maps an item (a sentence, an image, a user) to a list of numbers, a point in space, such that similar items land near each other. Two families:

| | Sparse (TF-IDF, BM25) | Dense (learned embeddings) |
| --- | --- | --- |
| Vector length | vocabulary size, tens of thousands | a few hundred to a few thousand |
| Non-zeros | the words in the text | all |
| Matches | shared words | shared meaning, learned from data |
| Fails on | synonyms and related words ("bake" vs "roast") | rare names, codes, exact strings |

**Search** compares the query vector with stored vectors. Comparing with all N of them (brute force) is exact and costs N dot products per query. An approximate index trades a little recall for a large speed-up. The IVF idea: cluster the vectors once, like sorting library books onto shelves by topic. At query time, find the few shelves whose centre is closest to the query and search only those books. You might miss a relevant book shelved elsewhere; scanning more shelves (`nprobe`) misses fewer.

```mermaid
flowchart LR
  subgraph Build once
    V[N vectors] --> K[k-means: nlist centroids]
    K --> L[Inverted lists: ids per centroid]
  end
  subgraph Per query
    Q[query vector] --> C[nearest nprobe centroids]
    C --> S[score only vectors in those lists]
    S --> T[top k]
  end
  L --> S
```

## The idea, precisely

**Cosine similarity.** For vectors a and b,

```text
cos(a, b) = a·b / (‖a‖ ‖b‖)
```

It ranges from −1 to 1 and ignores length, so a long document and a short one about the same thing can still match. If every vector is first scaled to unit length, cos(a, b) = a·b, a plain dot product. And for unit vectors

```text
‖a − b‖² = ‖a‖² + ‖b‖² − 2 a·b = 2 − 2 cos(a, b)
```

so sorting by smallest Euclidean distance and sorting by largest cosine give the same order. That is why vector databases let you choose "cosine", "inner product" or "L2", and why normalising once lets you use the cheapest.

**TF-IDF.** With N documents, df(t) the number of documents containing term t and count(t, d) the number of times t occurs in d, the smoothed weight used by scikit-learn is

```text
idf(t)      = ln((1 + N) / (1 + df(t))) + 1
tfidf(t, d) = count(t, d) · idf(t),   then scale the vector of d to unit length
```

Rare terms get large weights, words in every document get the minimum weight 1. Two texts that share no term have cosine exactly 0, whatever they mean.

**Dense embeddings from co-occurrence.** Let C[w, c] count how often words w and c appear in the same sentence, and P the probabilities obtained by dividing counts by the total. Pointwise mutual information compares the observed co-occurrence with what independence predicts:

```text
PMI(w, c) = log( P(w, c) / (P(w) P(c)) ),    PPMI = max(PMI, 0)
```

Take the SVD of the PPMI matrix, PPMI = U S Vᵀ, and keep the top k directions: the word vectors are the rows of U_k √S_k. Words with similar co-occurrence rows get similar vectors even if they never appear together. Neural methods such as word2vec reach similar vectors by a different route; Levy and Goldberg ([2014](#references)) showed that skip-gram with negative sampling implicitly factorises a shifted PMI matrix. Modern sentence-embedding models are Transformers trained with contrastive objectives (chapter [12.5](../../12-llms/05-training-embedding-models/README.md)), but they still output a vector you compare with cosine.

**Recall@k of an approximate search.** For query q, let E(q) be the exact top-k ids and A(q) the ids returned by the index. Then

```text
recall@k = (1/|Q|) Σ_q |A(q) ∩ E(q)| / k
```

This is a property of the index alone. It says nothing yet about whether the exact neighbours are relevant; that is measured in chapter 13.4.

**The cost of IVF.** With N vectors in nlist lists of about N/nlist each, a query computes nlist centroid scores plus nprobe·N/nlist vector scores:

```text
cost(nlist) ≈ nlist + nprobe · N / nlist
```

Setting the derivative 1 − nprobe·N/nlist² to zero gives nlist ≈ √(nprobe·N), which is why rules of thumb put nlist near a small multiple of √N. Recall depends on how often a true neighbour sits in a list whose centroid is not among the nprobe closest, which in turn depends on how clustered the data is.

**Graph indexes (HNSW).** Instead of clusters, link each vector to M of its near neighbours. To search, start at an entry point and repeatedly move to the neighbour closest to the query, keeping a candidate list of size ef. HNSW adds a hierarchy: a few vectors are also linked in sparser upper layers, so the search takes long jumps first and short steps at the bottom. It usually gives higher recall per unit of work than IVF at the cost of more memory for the links. You build a single-layer version in exercise 5.

**Zero-shot classification with label embeddings.** An embedding model puts a document and a description of its class close together, so a classifier needs no labelled examples at all: embed each class *description*, embed the document, and predict the class whose description has the highest cosine. The description is the whole "model", so its wording matters: it must use words the embedding model represents well, and say what the class is about, not only what it is called. A supervised alternative fits a linear classifier on the same embeddings; it needs labels but can learn what the descriptions cannot say. A third route scores each label with a natural-language-inference model: for the hypothesis "This text is about {label}", it computes how strongly the document *entails* it, and picks the label with the largest entailment score (the Hugging Face `zero-shot-classification` pipeline does this). It is slower, because it runs the model once per document and label, but it reads the document and hypothesis together.

**What a vector database adds to an index.** An index such as IVF answers "nearest k vectors". A vector database wraps it with the things an application needs: **upserts and deletes** without rebuilding (a new vector is filed in the list of its nearest centroid; a delete marks a "tombstone" that is skipped and removed later), **metadata filters** ("only documents in French, from 2024"), **persistence** and **replication**. Filtering has a trap. *Post-filtering* runs the vector search and then discards results whose metadata does not match: if only 2% of the vectors match, the top 10 holds about 0.2 matches, so the answer has fewer than k results or none. *Pre-filtering* restricts the search to matching vectors first, and returns k results whenever k exist (if the index probes enough lists to find them). Real systems also use hybrid strategies, and a filter that is very selective is often best served by scanning the matching vectors exactly.

**Domain shift.** An embedding model is only as good as its training distribution. Words and phrases it never saw get no useful vector, and texts from a new domain (medicine, law, code) cluster poorly. You measure it the same way as any retrieval quality: recall on queries from the new domain. The remedy is to adapt the embedding model to the target domain with unlabelled text, covered in [12.22](../../12-llms/22-embeddings-with-little-labelled-data/README.md), or to combine it with a lexical retriever ([13.5](../05-advanced-rag/README.md)).

## Build it

The code lives in [`src/vector_search.py`](src/vector_search.py).

### Step 1: TF-IDF from scratch, and its blind spot

```python
import time
import numpy as np
from vector_search import (CORPUS, TOPICS, CooccurrenceEmbedder, IVFIndex, TfidfEmbedder,
                           brute_force_search, l2_normalize, make_clustered_data,
                           make_training_corpus, recall_at_k, tokenize)

tfidf = TfidfEmbedder().fit(CORPUS)
X = tfidf.transform(CORPUS)
print("documents x vocabulary:", X.shape)
print("unit length:", np.allclose(np.linalg.norm(X, axis=1), 1))

queries = ["Which planet has rings?", "How do I bake a cake?"]
Q = tfidf.transform(queries)
for q, qv in zip(queries, Q):
    top = brute_force_search(qv, X, 2)[0]
    print(f"{q!r}: scores {np.round(qv @ X[top].T, 2)} -> {CORPUS[top[0]]!r}")
```

Expected output:

```text
documents x vocabulary: (24, 160)
unit length: True
'Which planet has rings?': scores [0.45 0.21] -> 'The telescope revealed rings around the distant planet.'
'How do I bake a cake?': scores [0. 0.] -> 'Simmer the tomato sauce slowly and season it with basil.'
```

The planet query shares "planet" and "rings" with the right sentence. The cake query shares no word with any document: its vector has cosine 0 with all 24, and the "top" result is just the first document. It happens to be about cooking because the corpus starts with cooking, not because the method understood anything. Always look at the score, not only the rank.

### Step 2: train a small dense embedding

Real embedding models learn from billions of sentences. To see the mechanism at a size that runs in a second, we train on 400 synthetic sentences, each a handful of words drawn from one of four topics plus filler words. This is an easy, made-up training set; what transfers is the idea that co-occurrence statistics put related words near each other.

```python
train = make_training_corpus(n_sentences=400, seed=0)
print(train[:2])
emb = CooccurrenceEmbedder(dim=16).fit(train)
V = l2_normalize(emb.vectors)
inverse = {i: w for w, i in emb.vocab.items()}
for word in ["bake", "goal"]:
    sims = V @ V[emb.vocab[word]]
    print(word, "->", [inverse[i] for i in np.argsort(-sims)[1:6]])
```

Expected output:

```text
['line values key it returns debug tests was', 'striker won goalkeeper weekend to new ball goal']
bake -> ['simmer', 'rise', 'roast', 'pan', 'eggs']
goal -> ['defence', 'game', 'match', 'midfielder', 'player']
```

The neighbours of "bake" are cooking words. Two words do not need to share a sentence to end up close: it is enough that they appear with the same other words. Now embed the documents and the failed query:

```python
D = emb.transform(CORPUS)
qd = emb.transform(["How do I bake a cake?"])[0]
top = brute_force_search(qd, D, 3)[0]
print(np.round(qd @ D[top].T, 2), [TOPICS[i] for i in top])

for name, M in [("TF-IDF", X), ("co-occurrence", D)]:
    S = M @ M.T
    np.fill_diagonal(S, -np.inf)              # a document is not its own neighbour
    nn = S.argmax(1)
    acc = np.mean([TOPICS[i] == TOPICS[j] for i, j in enumerate(nn)])
    print(f"{name:14} nearest neighbour has the same topic for {acc:.0%} of documents")
```

Expected output:

```text
[0.91 0.83 0.78] ['cooking', 'cooking', 'cooking']
TF-IDF         nearest neighbour has the same topic for 46% of documents
co-occurrence  nearest neighbour has the same topic for 100% of documents
```

The dense vectors bridge the vocabulary gap that TF-IDF cannot. The price: words the embedder never saw in training are ignored, and exact identifiers (an error code, a product number) are blurred into their topic. That trade-off is why chapter 13.5 combines both kinds of retriever.

### Step 3: exact search at scale

For the index we need many vectors. `make_clustered_data` draws unit vectors scattered around 100 random centres in 64 dimensions, a stand-in for real embeddings, which are also clustered by topic. The queries are fresh draws from the same distribution as the stored vectors: they share the base's cluster centres (`centre_seed=0`) but have their own random noise, so they are not copies of stored vectors (a stored vector would trivially find itself). Queries drawn around different centres would sit far from every stored vector and would not test the index fairly.

```python
base = make_clustered_data(n=20_000, dim=64, n_clusters=100, noise=1.6, seed=0)
queries = make_clustered_data(n=200, dim=64, n_clusters=100, noise=1.6, seed=1, centre_seed=0)

t0 = time.perf_counter()
exact = brute_force_search(queries, base, k=10)
t_exact = time.perf_counter() - t0
print(exact.shape, f"brute force: {t_exact * 1000 / len(queries):.2f} ms per query (time varies)")
```

Expected output (the time varies by machine):

```text
(200, 10) brute force: 1.80 ms per query (time varies)
```

Brute force did 200 × 20,000 = 4 million dot products. It is exact, so it is the ground truth for every approximate method. At this size it is perfectly usable; with 100 million vectors it would be 5,000 times slower per query.

### Step 4: an IVF index and its recall

```python
ivf = IVFIndex(nlist=128, seed=0).build(base)
sizes = sorted(len(ids) for ids in ivf.lists)
print("list sizes: smallest", sizes[:3], "largest", sizes[-3:])

print(f"{'nprobe':>6} {'recall@10':>9} {'scanned':>8}")
for nprobe in [1, 2, 4, 8, 16, 32]:
    results = [ivf.search(q, k=10, nprobe=nprobe) for q in queries]
    rec = recall_at_k([ids for ids, _ in results], exact)
    scanned = np.mean([n for _, n in results]) / len(base)
    print(f"{nprobe:>6} {rec:>9.3f} {scanned:>8.1%}")
```

Expected output:

```text
list sizes: smallest [32, 37, 37] largest [226, 228, 247]
nprobe recall@10  scanned
     1     0.761     0.9%
     2     0.867     1.6%
     4     0.912     3.2%
     8     0.943     6.3%
    16     0.966    12.4%
    32     0.984    24.8%
```

Read the table as a menu. Scanning 12% of the data finds 97% of the true top 10; scanning a quarter finds 98%. Scanning one list is fast and misses about a quarter of the neighbours: the noise is large enough that many of a query's true neighbours are filed under a different centroid than the one nearest the query, and only a higher `nprobe` reaches them. Which row you choose depends on what a missed neighbour costs you, and you can only choose if you measured recall. The "scanned" column is a machine-independent measure of work; timing it on your hardware is exercise 3.

### Step 5: zero-shot classification with label embeddings

We reuse the embedder of Step 2 (`emb`). The test set is 400 documents, each with six topic words, about a quarter of which are swapped for words of another topic, plus two filler words. The code is in [`src/zero_shot_embed.py`](src/zero_shot_embed.py). The same four classes are described in five different ways, and we also fit a supervised classifier on a few labelled documents. The topic names themselves ("cooking", "football") are not words the embedder met in training:

```python
from sklearn.linear_model import LogisticRegression
from zero_shot_embed import TOPIC_ORDER, confusion_matrix, make_labelled_docs, zero_shot_predict, zero_shot_predict_loop

test_texts, test_y = make_labelled_docs(400, seed=11, mix=0.25)
test_vecs = emb.transform(test_texts)
print("classes:", TOPIC_ORDER, "| chance 0.25")
wordings = {
    "topic names": TOPIC_ORDER,
    "one keyword each": ["space", "recipe", "game", "code"],
    "one ambiguous keyword": ["space", "season", "season", "code"],      # 'season' is a cooking word and a football word
    "four-word descriptions": ["planet star space telescope", "kitchen recipe bake cake",
                               "football match goal team", "python code program function"],
    "misleading words": ["bug", "goal", "pan", "moon"],
}
for name, labels in wordings.items():
    label_vecs = emb.transform(labels)
    pred = zero_shot_predict(test_vecs, label_vecs)
    print(f"{name:24s} accuracy {np.mean(pred == test_y):.3f}   (label vectors with length 0: {int((np.linalg.norm(label_vecs, axis=1) == 0).sum())})")
```

```text
classes: ['astronomy', 'cooking', 'football', 'programming'] | chance 0.25
topic names              accuracy 0.230   (label vectors with length 0: 4)
one keyword each         accuracy 0.938   (label vectors with length 0: 0)
one ambiguous keyword    accuracy 0.647   (label vectors with length 0: 0)
four-word descriptions   accuracy 0.938   (label vectors with length 0: 0)
misleading words         accuracy 0.022   (label vectors with length 0: 0)
```

Read the five rows as five different classifiers built from the same embedder. The topic names are unknown words, so their vectors are all zero and every document gets the same prediction: chance. One keyword per class from the embedder's vocabulary is enough for 0.94. The ambiguous keyword splits cooking and football (both labels are the same vector, so the argmax can only ever pick one of the two) and costs about a third of the accuracy. The misleading words are real words, but each sits in the wrong topic, so the classifier is wrong far *below* chance: a confident, systematic error that a label-free evaluation would never reveal. That is the reason to keep a small labelled set even for zero-shot: it measures the wording. Now the supervised comparison and the confusion matrix of the best description:

```python
descr = emb.transform(wordings["four-word descriptions"])
pred = zero_shot_predict(test_vecs, descr)
print("confusion matrix, rows = true class, columns = predicted:")
print(confusion_matrix(test_y, pred, 4))
print("vectorised argmax equals the loop on all documents:", bool((pred == zero_shot_predict_loop(test_vecs, descr)).all()))
for n in [8, 40, 200]:
    texts, y = make_labelled_docs(n, seed=3, mix=0.25)
    clf = LogisticRegression(max_iter=1000, C=10.0).fit(emb.transform(texts), y)
    print(f"linear probe on {n:3d} labelled documents: {clf.score(test_vecs, test_y):.3f}")
```

```text
confusion matrix, rows = true class, columns = predicted:
[[ 87   2   1   2]
 [  2  89   4   4]
 [  3   0 111   4]
 [  2   1   0  88]]
vectorised argmax equals the loop on all documents: True
linear probe on   8 labelled documents: 0.912
linear probe on  40 labelled documents: 0.868
linear probe on 200 labelled documents: 0.925
```

The zero-shot classifier with good descriptions is as accurate as a probe trained on 200 labelled documents, and the confusion matrix shows where it errs: documents that mix two topics. The probe needs labels but needs no wording. In practice the two are combined: start zero-shot to get going and to find the hard cases, label those, and fit a probe or fine-tune ([12.4](../../12-llms/04-fine-tuning-encoders/README.md)).

### Step 6: a filtered vector index

[`src/vector_db_filter.py`](src/vector_db_filter.py) wraps the IVF index of Step 4 in a `FilteredIVF` with one metadata value per vector (here a random category from 50, so about 2% of vectors match any one category), an `upsert`, a `delete`, and three searches: post-filter, post-filter with an over-fetch, and pre-filter. We ask for the 10 nearest vectors with category 7, probing 16 lists, and compare with the exact filtered answer:

```python
from vector_db_filter import FilteredIVF

meta = np.random.default_rng(3).integers(0, 50, size=len(base))
db = FilteredIVF(ivf, meta)
print("vectors with category 7:", int((meta == 7).sum()), "of", len(base))
print(f"{'strategy':<22}{'mean results':>13}{'fewest':>8}{'recall vs exact filtered':>26}")
for name, overfetch in [("post-filter", 1), ("post-filter, fetch 10x", 10), ("post-filter, fetch 50x", 50), ("pre-filter", None)]:
    sizes, recalls = [], []
    for q in queries:
        truth = db.exact_filtered(q, 10, 7)
        got = db.search_pre_filter(q, 10, 16, 7)[0] if overfetch is None else db.search_post_filter(q, 10, 16, 7, overfetch)
        sizes.append(len(got)); recalls.append(len(set(got) & set(truth)) / 10)
    print(f"{name:<22}{np.mean(sizes):>13.2f}{min(sizes):>8d}{np.mean(recalls):>26.3f}")
```

```text
vectors with category 7: 382 of 20000
strategy               mean results  fewest  recall vs exact filtered
post-filter                    0.20       0                     0.020
post-filter, fetch 10x         2.01       0                     0.201
post-filter, fetch 50x         8.78       4                     0.630
pre-filter                    10.00      10                     0.631
```

Plain post-filtering returns about 0.2 results per query, and often none: the top 10 of the whole collection hardly ever contains a category-7 vector. Fetching more helps but must be tuned to how selective the filter is (50 times more still falls short of 10). Pre-filtering returns 10 every time, because it keeps probing more lists until it has 10 matching candidates. Its recall against the exact filtered answer is no better than the best post-filter (0.63 here) because the 382 matching vectors are spread over all lists, so the probed ones hold only some of the true neighbours: a filtered index needs a larger nprobe than an unfiltered one for the same recall. Now an upsert and a delete, with no rebuild:

```python
rng = np.random.default_rng(5)
new_vec = l2_normalize(rng.normal(size=(1, base.shape[1])))[0]
new_id = db.upsert(new_vec, meta=7)
print("after upsert, nearest category-7 vector to the new vector is the new one:", db.search_pre_filter(new_vec, 1, 16, 7)[0][0] == new_id)
db.delete(new_id)
print("after delete, results contain it:", new_id in db.search_pre_filter(new_vec, 10, 128, 7)[0])
```

```text
after upsert, nearest category-7 vector to the new vector is the new one: True
after delete, results contain it: False
```

A deleted vector stays in its list as a tombstone until the index is compacted; production systems rebuild or compact periodically, and a new vector is filed under the *old* centroids, so heavy insertion eventually needs retraining the clustering.

### Step 7: domain shift

The embedder of Step 2 saw four topics. We evaluate it on documents from a second domain it never saw (medicine, law, finance), and on documents of its own domain. Each query is three words of a document; the score is the share of the query's top 10 documents that have the topic of the query's source document (chance is about one in three, the share of the most common topic). Then we adapt: retrain the embedder on the original text plus unlabelled text from the new domain, with no labels at all.

```python
from vector_db_filter import DOMAIN2_WORDS, make_docs_and_queries, topic_precision
from vector_search import TOPIC_WORDS

docs_in, queries_in, topic_in = make_docs_and_queries(TOPIC_WORDS, 200, seed=1)
docs_new, queries_new, topic_new = make_docs_and_queries(DOMAIN2_WORDS, 200, seed=2)
rng = np.random.default_rng(9)
unlabelled = []
for _ in range(400):
    words = list(rng.choice(DOMAIN2_WORDS[sorted(DOMAIN2_WORDS)[int(rng.integers(3))]], size=6, replace=False))
    unlabelled.append(" ".join(words + ["the", "a"]))
emb_adapted = CooccurrenceEmbedder(dim=16).fit(make_training_corpus(400, seed=0) + unlabelled)

print(f"{'embedder':<26}{'original domain':>17}{'new domain':>12}")
for name, e in [("trained on the original", emb), ("adapted with new text", emb_adapted)]:
    print(f"{name:<26}{topic_precision(e.transform, docs_in, queries_in, topic_in):>17.3f}"
          f"{topic_precision(e.transform, docs_new, queries_new, topic_new):>12.3f}")
print("share of new-domain query words unknown to the original embedder:",
      f"{np.mean([w not in emb.vocab for q in queries_new for w in q.split()]):.0%}")
```

```text
embedder                    original domain  new domain
trained on the original               1.000       0.340
adapted with new text                 1.000       1.000
share of new-domain query words unknown to the original embedder: 100%
```

On its own domain the embedder is perfect; on the new domain it is at chance, because every query word is unknown to it, every query vector is zero, and the ranking is arbitrary. A few hundred unlabelled sentences of the new domain are enough for this small model to recover completely. With a real embedding model the shift is gradual rather than total (it has seen some medical text), but the recipe is the same: measure recall on your own queries first, and adapt with unlabelled domain text if it is low ([12.22](../../12-llms/22-embeddings-with-little-labelled-data/README.md) does that for a Transformer encoder).

### Step 8: three more ways to search less: LSH, a graph and product quantization

IVF is one answer to "do not look at everything". [`src/ann_indexes.py`](src/ann_indexes.py) adds three others, all scored against the same exact ground truth as Step 4.

**Random-hyperplane LSH.** Draw random hyperplanes; a vector's hash is the sign pattern of its projections. Two unit vectors at angle θ fall on the same side of a random hyperplane with probability 1 − θ/π, so near vectors share more bits. Use several hash tables of a few bits each and take the union of the buckets a query lands in. We first check the collision formula by simulation, then sweep the number of bits and tables.

```python
from ann_indexes import (HyperplaneLSH, ProductQuantizer, SmallWorldIndex, collision_probability)

rng = np.random.default_rng(0)
a = np.zeros(64); a[0] = 1.0
for theta in (0.3, 1.0, 2.0):
    b = np.zeros(64); b[0], b[1] = np.cos(theta), np.sin(theta)
    planes = rng.normal(size=(100_000, 64))
    same = np.mean(np.sign(planes @ a) == np.sign(planes @ b))
    print(f"theta {theta:.1f}: collision probability simulated {same:.3f}, formula {collision_probability(theta):.3f}")

print(f"{'bits':>4} {'tables':>6} {'recall@10':>9} {'scanned':>8}")
for bits, tables in [(8, 4), (8, 16), (12, 16)]:
    lsh = HyperplaneLSH(64, bits, tables).build(base)
    res = [lsh.search(q, 10) for q in queries]
    print(f"{bits:>4} {tables:>6} {recall_at_k([ids for ids, _ in res], exact):>9.3f} {np.mean([n for _, n in res]) / len(base):>8.1%}")
```

Expected output:

```text
theta 0.3: collision probability simulated 0.904, formula 0.905
theta 1.0: collision probability simulated 0.681, formula 0.682
theta 2.0: collision probability simulated 0.362, formula 0.363
bits tables recall@10  scanned
   8      4     0.147     1.8%
   8     16     0.479     7.2%
  12     16     0.109     0.6%
```

The formula holds. The sweep shows the trade-off in two knobs: more bits make buckets small and precise (fast, low recall), more tables give each neighbour more chances to share a bucket (higher recall, more work). On this noisy clustered data LSH is clearly behind: at 7 percent scanned it finds 0.48 of the neighbours where IVF finds 0.87 at 1.6 percent. That is typical: LSH has strong guarantees in the worst case, while IVF and graphs exploit the clusters in the data.

**A navigable small-world graph.** Link every vector to its 12 nearest neighbours. To search, start at a random node and repeatedly expand the best candidate, keeping the `ef` best nodes found; stop when no candidate can beat the worst one kept. `ef` plays the role of `nprobe`. With a second, sparse layer (5 percent of the nodes, with their own graph) the search first walks that layer to a good entry point, which is the idea of HNSW with two levels. Here the neighbour lists are built exactly with matrix products; real HNSW inserts points one by one to avoid that quadratic step.

```python
print(f"{'index':<22}{'ef':>4} {'recall@10':>10} {'scanned':>8}")
for name, frac in [("one layer", 0.0), ("two layers", 0.05)]:
    sw = SmallWorldIndex(m=12, upper_fraction=frac).build(base)
    for ef in (10, 20, 40, 80):
        res = [sw.search(q, 10, ef) for q in queries]
        print(f"{name:<22}{ef:>4} {recall_at_k([ids for ids, _ in res], exact):>10.3f} {np.mean([n for _, n in res]) / len(base):>8.1%}")
```

Expected output:

```text
index                   ef  recall@10  scanned
one layer               10      0.450     0.8%
one layer               20      0.602     1.2%
one layer               40      0.792     1.8%
one layer               80      0.889     2.7%
two layers              10      0.475     0.8%
two layers              20      0.651     1.2%
two layers              40      0.800     1.7%
two layers              80      0.883     2.6%
```

The graph reaches 0.89 recall while scoring under 3 percent of the vectors, close to IVF at 3 percent (0.91 with `nprobe` 4). The second layer helps a little at small `ef` and nothing at large `ef`: with 20,000 vectors, a random start is already near enough. Its value is at hundreds of millions of vectors, where greedy walks from a random node are long. Graphs cost memory (12 neighbour ids per vector) and are harder to update and to filter than IVF, which is why vector databases offer both.

**Product quantization.** Compress each 64-dimensional float vector (256 bytes) into 8 bytes: split it into eight 8-dimensional pieces, learn 256 centroids per piece with k-means, and store for each piece only the index of the nearest centroid. At query time keep the query exact and build one table per piece of its inner products with the 256 centroids; a vector's score is then eight lookups added up (asymmetric distance computation).

```python
pq = ProductQuantizer(m=8, ks=256).fit(base)
codes = pq.encode(base)
q = queries[0]
adc = pq.scores(q, codes)
print("bytes per vector:", pq.bytes_per_vector(), "against", base.shape[1] * 4)
print("lookup score equals inner product with the reconstruction:", np.allclose(adc, pq.decode(codes) @ q))
err = np.mean(np.sum((pq.decode(codes) - base) ** 2, axis=1))
print(f"mean squared reconstruction error {err:.3f} (unit vectors have squared norm 1)")
top = [np.argsort(-pq.scores(q, codes), kind="stable")[:10] for q in queries]
print("recall@10, codes only:", round(recall_at_k(top, exact), 3))
rerank = []
for q in queries:
    cand = np.argsort(-pq.scores(q, codes), kind="stable")[:100]
    rerank.append(cand[np.argsort(-(base[cand] @ q), kind="stable")[:10]])
print("recall@10, re-rank the best 100 with the exact vectors:", round(recall_at_k(rerank, exact), 3))
```

Expected output:

```text
bytes per vector: 8 against 256
lookup score equals inner product with the reconstruction: True
mean squared reconstruction error 0.298 (unit vectors have squared norm 1)
recall@10, codes only: 0.349
recall@10, re-rank the best 100 with the exact vectors: 0.845
```

Compression by a factor of 32 costs a lot of ranking quality on its own: the codes find a third of the true top 10. Re-ranking the best 100 candidates with the exact vectors (which sit on slower storage, read only for 100 vectors) restores 0.85 recall. That two-stage pattern, cheap scores over everything and exact scores over a short list, is what large vector databases do, often combined with IVF (an IVF-PQ index).

**The menu.**

| index | extra memory per vector | recall@10 | vectors scored per query |
| --- | --- | --- | --- |
| brute force | 0 | 1.0 | 100% |
| IVF, nprobe 4 | 4 bytes (list id) | 0.91 | 3.2% |
| LSH, 8 bits x 16 tables | 16 bytes (hash keys) | 0.48 | 7.2% |
| graph, ef 80 | 48 bytes (12 ids) | 0.89 | 2.7% |
| PQ, 8 bytes, re-rank 100 | none: codes replace the vectors for the first pass | 0.85 | 100% cheap lookups, 100 exact |

Pick by what binds: memory (PQ), update rate and filtering (IVF), latency at high recall (graph). Always measure recall against brute force on your own vectors, as in Step 4.

## Use it

scikit-learn's `TfidfVectorizer` with default settings computes exactly our TF-IDF, and `NearestNeighbors` does brute-force search:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

sk = TfidfVectorizer().fit(CORPUS)
print("max difference from ours:", np.abs(sk.transform(CORPUS).toarray() - X).max() < 1e-12)

nn = NearestNeighbors(n_neighbors=10, algorithm="brute", metric="cosine").fit(base)
_, sk_ids = nn.kneighbors(queries)
print("same neighbours as our brute force:", recall_at_k(sk_ids, exact))
```

Expected output:

```text
max difference from ours: True
same neighbours as our brute force: 1.0
```

For real workloads use a library built for it. FAISS ([Douze et al. 2024](#references)) implements flat (brute-force), IVF, product-quantised and HNSW indexes on CPU and GPU. It is not in this book's requirements; this optional sketch shows the same experiment (`pip install faiss-cpu`):

```python
# no-run
import faiss

d = base.shape[1]
xb, xq = base.astype("float32"), queries.astype("float32")   # unit vectors: inner product = cosine

flat = faiss.IndexFlatIP(d)                 # exact
flat.add(xb)
_, exact_ids = flat.search(xq, 10)

quantizer = faiss.IndexFlatIP(d)
ivf = faiss.IndexIVFFlat(quantizer, d, 128, faiss.METRIC_INNER_PRODUCT)
ivf.train(xb)
ivf.add(xb)
ivf.nprobe = 16
_, ivf_ids = ivf.search(xq, 10)

hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)   # M = 32 links per node
hnsw.hnsw.efSearch = 64
hnsw.add(xb)
_, hnsw_ids = hnsw.search(xq, 10)
print(recall_at_k(ivf_ids, exact_ids), recall_at_k(hnsw_ids, exact_ids))
```

Vector databases (pgvector for PostgreSQL, Qdrant, Milvus, Weaviate, Elasticsearch and others, as of 2026) wrap the same index types with storage, filtering and updates, as in Step 6. The number of vectors per document is a design choice too: one vector per document, one per chunk, or both ([13.4](../04-retrieval-augmented-generation/README.md), Step 7).

For real dense embeddings you call a pretrained model. Both options below are optional and download weights or call a paid API:

```python
# no-run
from sentence_transformers import SentenceTransformer        # pip install sentence-transformers
model = SentenceTransformer("<an embedding model from the Hugging Face hub>")
doc_vectors = model.encode(CORPUS, normalize_embeddings=True)

from openai import OpenAI                                     # any OpenAI-compatible embeddings endpoint
client = OpenAI()
resp = client.embeddings.create(model="<current-embedding-model-id>", input=CORPUS)
doc_vectors = l2_normalize(np.array([item.embedding for item in resp.data]))
```

Zero-shot classification with a real embedding model, and with an entailment model. Both download weights, so they do not run in the book:

```python
# no-run
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("<an embedding model from the Hugging Face hub>")
labels = ["a recipe or cooking text", "an astronomy text", "a football report", "a programming question"]
label_vecs = model.encode(labels, normalize_embeddings=True)          # describe the classes, do not just name them
doc_vecs = model.encode(["The striker scored in the final minute."], normalize_embeddings=True)
print(labels[int((doc_vecs @ label_vecs.T).argmax())])

from transformers import pipeline                                      # NLI-based zero-shot
nli = pipeline("zero-shot-classification", model="<an NLI model, e.g. an MNLI-trained BART>")
print(nli("The striker scored in the final minute.", candidate_labels=["cooking", "astronomy", "football", "programming"],
          hypothesis_template="This text is about {}."))
```

Embed queries and documents with the same model, and if the model's documentation says to add a prefix such as "query:" to queries, do it.

Which embedding model to put in the index is itself a measured choice: published leaderboards score models per task (retrieval, clustering, classification, similarity), and the best model on one need not be best on another. [12.5, Step 9](../../12-llms/05-training-embedding-models/README.md) builds a miniature of that comparison; for your own corpus, measure recall@k on a few hundred real queries before choosing.

## Common mistakes

- **Inner product on unnormalised vectors.** An inner-product index ranks long vectors higher regardless of direction. Normalise once at insert time and at query time, or use the cosine metric.
- **Mixing embedding models.** Vectors from two models (or two versions of one model) live in unrelated spaces. Re-embed the whole collection when you change the model, and store the model name with the index.
- **Reading rank without score.** The cake query's "top" result had cosine 0. Keep a minimum similarity threshold, or at least log the score.
- **Measuring an ANN index only by speed.** Every approximate index can be made fast by scanning less. Report recall@k against brute force on held-out queries for each setting.
- **Comparing indexes at different recall.** A graph at 0.7 recall and IVF at 0.95 are not comparable. Fix the recall you need, then compare the work, the memory and the build time.
- **Testing with stored vectors as queries.** A stored vector finds itself at similarity 1, which inflates recall. Use separate queries.

## Summary

- An embedding maps items to vectors so that similar items are close; for unit vectors, cosine, dot product and Euclidean distance give the same ranking (‖a − b‖² = 2 − 2cos).
- TF-IDF is a sparse embedding that matches shared words only; texts with no shared word score exactly 0.
- Dense embeddings learn from co-occurrence (PPMI + SVD here, neural contrastive training in practice) and bridge synonyms, but blur exact identifiers.
- Brute-force search is exact and O(N) per query; it is the ground truth for approximate indexes.
- IVF clusters the vectors and scans only nprobe lists; cost ≈ nlist + nprobe·N/nlist, and recall@k against brute force tells you what the speed-up costs.
- LSH hashes by random hyperplanes (collision probability 1 − θ/π per bit), a neighbour graph searches greedily with a beam of `ef` candidates, and product quantization stores 8 bytes instead of 256 and scores by table lookups; each trades recall for scanning less or storing less.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Salton, G., Wong, A., Yang, C. S. (1975). A vector space model for automatic indexing. *Communications of the ACM*, 18(11), 613–620. https://doi.org/10.1145/361219.361220
- Spärck Jones, K. (1972). A statistical interpretation of term specificity and its application in retrieval. *Journal of Documentation*, 28(1), 11–21. https://doi.org/10.1108/eb026526
- Harris, Z. S. (1954). Distributional structure. *Word*, 10(2–3), 146–162. https://doi.org/10.1080/00437956.1954.11659520
- Levy, O., Goldberg, Y. (2014). Neural Word Embedding as Implicit Matrix Factorization. *NeurIPS 27*. https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization
- Sivic, J., Zisserman, A. (2003). Video Google: A text retrieval approach to object matching in videos. *ICCV*. https://doi.org/10.1109/ICCV.2003.1238663
- Jégou, H., Douze, M., Schmid, C. (2011). Product quantization for nearest neighbor search. *IEEE TPAMI*, 33(1), 117–128. https://doi.org/10.1109/TPAMI.2010.57
- Malkov, Y. A., Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE TPAMI*, 42(4), 824–836. https://doi.org/10.1109/TPAMI.2018.2889473
- Douze, M., et al. (2024). The Faiss library. arXiv:2401.08281. https://arxiv.org/abs/2401.08281
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6, section "Retrieval Algorithms".
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 8, "Semantic Search and Retrieval-Augmented Generation".
- Yin, W., Hay, J., Roth, D. (2019). Benchmarking zero-shot text classification: datasets, evaluation and entailment approach. *EMNLP-IJCNLP 2019*. https://doi.org/10.18653/v1/D19-1404
