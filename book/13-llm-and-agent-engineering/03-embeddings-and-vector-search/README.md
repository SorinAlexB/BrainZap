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

Vector databases (pgvector for PostgreSQL, Qdrant, Milvus, Weaviate, Elasticsearch and others, as of 2026) wrap the same index types with storage, filtering and updates.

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

Embed queries and documents with the same model, and if the model's documentation says to add a prefix such as "query:" to queries, do it.

## Common mistakes

- **Inner product on unnormalised vectors.** An inner-product index ranks long vectors higher regardless of direction. Normalise once at insert time and at query time, or use the cosine metric.
- **Mixing embedding models.** Vectors from two models (or two versions of one model) live in unrelated spaces. Re-embed the whole collection when you change the model, and store the model name with the index.
- **Reading rank without score.** The cake query's "top" result had cosine 0. Keep a minimum similarity threshold, or at least log the score.
- **Measuring an ANN index only by speed.** Every approximate index can be made fast by scanning less. Report recall@k against brute force on held-out queries for each setting.
- **Testing with stored vectors as queries.** A stored vector finds itself at similarity 1, which inflates recall. Use separate queries.

## Summary

- An embedding maps items to vectors so that similar items are close; for unit vectors, cosine, dot product and Euclidean distance give the same ranking (‖a − b‖² = 2 − 2cos).
- TF-IDF is a sparse embedding that matches shared words only; texts with no shared word score exactly 0.
- Dense embeddings learn from co-occurrence (PPMI + SVD here, neural contrastive training in practice) and bridge synonyms, but blur exact identifiers.
- Brute-force search is exact and O(N) per query; it is the ground truth for approximate indexes.
- IVF clusters the vectors and scans only nprobe lists; cost ≈ nlist + nprobe·N/nlist, and recall@k against brute force tells you what the speed-up costs.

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
