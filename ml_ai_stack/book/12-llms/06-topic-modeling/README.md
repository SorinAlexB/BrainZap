# 12.6 Text clustering and topic modeling

> Track: **Deep** · Time: ~80 min · Prerequisites: [12.3 Encoder models: BERT](../03-encoder-models-bert/README.md), [12.5 Training embedding models](../05-training-embedding-models/README.md), [6.14 Clustering](../../06-classical-ml/14-clustering/README.md), [3.13 Bayesian inference](../../03-probability-and-statistics/13-bayesian-inference/README.md)
>
> You will be able to: fit LDA with scikit-learn and with a collapsed Gibbs sampler you wrote, build a BERTopic-style pipeline (embed, reduce, cluster, c-TF-IDF) from its parts, and tell from measurements when mixtures (LDA) or hard clusters (embeddings) fit a corpus better.

**Origin.** Latent semantic analysis ([Deerwester et al. 1990](#references)) factorised the word-document matrix; probabilistic LSA ([Hofmann 1999](#references)) gave it a statistical model; latent Dirichlet allocation ([Blei, Ng and Jordan 2003](#references)) made that model fully Bayesian. [Griffiths and Steyvers (2004)](#references) showed how to fit it with a collapsed Gibbs sampler. BERTopic ([Grootendorst 2022](#references)) took a different route, with no generative model: embed the documents with a language model, reduce and cluster the embeddings, and describe each cluster with a class-based TF-IDF.

## Why this matters

You have 50,000 support tickets, survey answers or papers and no labels. "What are people writing about?" is the first question, and you cannot read them all. A topic model answers it: a short list of themes, each described by words, and for every document which themes it contains. It is also a data-cleaning tool (find the odd cluster), a retrieval aid (group documents before search) and a way to audit a labelled data set. Two families dominate. The classic one models word counts and gives each document a *mixture* of topics. The modern one clusters embeddings and gives each document *one* topic, which is simpler to use and sees meaning beyond exact words ([Alammar and Grootendorst 2024](#references), chapter 5). This chapter builds both on a corpus where the true answer is known, so you can see when each works.

## Intuition

Imagine each document as a bag of words and each topic as a distribution over words: food has `bread`, `soup`, `pan` with high probability; sport has `team`, `coach`, `match`. A document about a cooking competition draws some words from food and some from sport. A topic model works backwards: given only the bags, find topics and per-document mixtures that explain them.

The embedding route skips the probability model. A pretrained encoder turns each document into a vector, documents about the same thing land close together, a clustering algorithm finds the groups, and each group is *named* by the words that are unusually frequent in it compared with the other groups. That last step is c-TF-IDF.

```mermaid
flowchart LR
    D["documents"] --> E["embed<br/>(language model)"]
    E --> R["reduce<br/>(PCA here, UMAP in BERTopic)"]
    R --> C["cluster<br/>(HDBSCAN or k-means)"]
    C --> T["c-TF-IDF:<br/>words that mark each cluster"]
    D --> B["bag of words per cluster"]
    B --> T
```

Our corpus follows the LDA story directly. Each of 240 documents has 8 sentences; the document draws topic proportions (food, sport, weather, music) from a Dirichlet distribution, and each sentence picks one topic from those proportions and is written by the toy language of [12.3](../03-encoder-models-bert/README.md). Real corpora are messier, but the ground truth lets us score every method.

## The idea, precisely

**LDA, the generative story.** With K topics, vocabulary size V, and priors α (documents) and β (topics):

```text
for each topic k:      φ_k ~ Dirichlet(β, ..., β)          word distribution of topic k   (V numbers)
for each document d:   θ_d ~ Dirichlet(α, ..., α)          topic mixture of document d     (K numbers)
    for each token position i in d:
        z_di ~ Categorical(θ_d)                            which topic wrote this token
        w_di ~ Categorical(φ_{z_di})                       which word that topic wrote
```

Only the words w are observed. Small α means documents concentrate on few topics; small β means topics concentrate on few words. Fitting means inferring φ and θ (and z) from w.

**Collapsed Gibbs sampling.** Because the Dirichlet is conjugate to the categorical, φ and θ can be integrated out analytically, leaving a distribution over only the topic assignments z. Gibbs sampling then resamples one token's topic at a time given all the others. Let n_dk be the number of tokens of document d currently assigned to topic k, n_kw the number of times word w is assigned to topic k, and n_k = Σ_w n_kw, all *excluding the token being resampled*. Then ([Griffiths and Steyvers 2004](#references)):

```text
P(z_di = k | everything else)  ∝  (n_dk + α) · (n_kw + β) / (n_k + V·β)
```

Read it as a product of two questions: how much does document d already use topic k (n_dk + α), and how much does topic k already like word w (a smoothed relative frequency). After enough sweeps the counts estimate the quantities we wanted:

```text
φ_kw = (n_kw + β) / (n_k + V·β)         θ_dk = (n_dk + α) / (n_d + K·α)
```

The sampler's progress can be tracked by the log-probability of the words given the assignments, with φ integrated out; it rises quickly and then fluctuates around a plateau.

**c-TF-IDF.** Put all documents of cluster c together as one big document and count words: tf_{c,t}. Weight each count by how rare the word is across clusters ([Grootendorst 2022](#references)):

```text
W_{c,t} = tf_{c,t} · log(1 + A / f_t)       f_t = Σ_c tf_{c,t},     A = average number of words per cluster
```

A word that every cluster uses a lot (large f_t) has a small multiplier; a word concentrated in one cluster has a large one. The top-weighted words of a cluster are its description. Note what is missing: the weights depend only on the cluster assignment, not on which embedding or clustering method produced it, which is why the pipeline is modular.

**Evaluating topics.** With ground truth we can use *purity* (share of a topic's top words that belong to one true topic) and the adjusted Rand index (ARI, 1 for identical partitions, about 0 for random) between predicted and true dominant topics. Without ground truth, use *coherence*: do a topic's top words appear in the same documents? We use NPMI, the normalised pointwise mutual information averaged over word pairs, with probabilities from document frequencies:

```text
NPMI(a, b) = log( p(a,b) / (p(a) p(b)) ) / -log p(a,b)        between -1 and 1
```

**Representation models.** The c-TF-IDF words of a cluster are a first description, but they can be improved by a second pass over a *candidate list* (say the top 30 words), without touching the clustering. (1) *KeyBERT-style reranking*: embed the candidate words, embed the topic (the mean of the embeddings of its most representative documents, those whose c-TF-IDF row has the highest cosine with the topic's row) and keep the candidates closest to the topic embedding. Words are then scored by meaning, not only by counts. (2) *Maximal marginal relevance* (MMR, [Carbonell and Goldstein 1998](#references)) adds diversity: it picks words one at a time, each time maximising λ·sim(w, topic) − (1 − λ)·max over chosen s of sim(w, s). With λ = 1 it is the plain similarity ranking; smaller λ pushes out words close to the ones already chosen, such as synonyms. (3) *Generated labels*: give a language model the topic's best documents and keywords with a prompt that asks for a short label; this takes one call per topic, not per document. BERTopic offers all three, and combinations. Beyond representation, the same fitted model supports *topic search* (`find_topics`: the cosine between a search term's embedding and each topic embedding), *dynamic topics* (c-TF-IDF recomputed per time slice, using the same clusters), *hierarchical topics* (merge topics whose centroids are most similar) and *guided topics* (seed words that pull chosen topics). *Online* variants update clusters as documents arrive.

## Build it

The code is in [`src/topic_pipeline.py`](src/topic_pipeline.py); the corpus is [`data/topic_docs.json`](data/topic_docs.json) (80 KB), produced by `make_corpus(seed=0)`.

### Step 1: the corpus

```python
import numpy as np
from topic_pipeline import (STOP_WORDS, GibbsLDA, class_counts, ctfidf, dominant_topic, embed_documents,
                            load_corpus, make_corpus, match_topics, npmi_coherence, top_words, topic_purity)

data = load_corpus()
docs, theta, names = data["docs"], np.array(data["theta"]), data["topics"]
dominant = dominant_topic(theta)
print(len(docs), "documents,", sum(len(d.split()) for d in docs), "words")
print(docs[0])
print("true shares:", {n: float(p) for n, p in zip(names, theta[0])})
print("documents per dominant topic:", np.bincount(dominant).tolist())
print(f"mean share of a document's main topic: {theta.max(1).mean():.2f};  documents about a single topic: {np.mean(theta.max(1) == 1):.0%}")
```

```text
240 documents, 13118 words
the fog chills near the damp wind. the singer writes near the loud keyboard today. the gig chants near the memorable song now. the pan and the chef slices. the song and the album sings. the bread cuts with the warm pan. the shower and the fog brightens. the soup eats near the hot bread.
true shares: {'food': 0.375, 'sport': 0.0, 'weather': 0.25, 'music': 0.375}
documents per dominant topic: [66, 68, 54, 52]
mean share of a document's main topic: 0.73;  documents about a single topic: 17%
```

Only about one document in six is about a single topic; most mix two or three. A hard assignment of one topic per document is therefore only an approximation, and we use the dominant topic as the reference label with that caveat.

### Step 2: LDA with scikit-learn

LDA models word *counts*, so we make a document-term matrix. Function words and fillers (`the`, `near`, `today`) belong to no topic; as in most topic-model pipelines we drop them with a stop-word list.

```python
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import adjusted_rand_score

cv = CountVectorizer(stop_words=STOP_WORDS)
X = cv.fit_transform(docs)
vocab = np.array(cv.get_feature_names_out())
index = {w: i for i, w in enumerate(vocab)}
print("document-term matrix:", X.shape, "non-stop word tokens:", int(X.sum()))

lda = LatentDirichletAllocation(n_components=4, doc_topic_prior=0.3, topic_word_prior=0.1,
                                learning_method="batch", max_iter=50, random_state=0).fit(X)
for k, words in enumerate(top_words(lda.components_, vocab, 8)):
    print(f"topic {k}: {' '.join(words)}   purity {topic_purity(words):.2f}   NPMI {npmi_coherence(words, X, index):.2f}")
sk_theta = lda.transform(X)
print("ARI of the dominant LDA topic vs the true dominant topic:", round(adjusted_rand_score(dominant, sk_theta.argmax(1)), 3))
```

```text
document-term matrix: (240, 104) non-stop word tokens: 7034
topic 0: chef pan cake meal bread cook pastry pot   purity 1.00   NPMI 0.36
topic 1: squad game prize athlete match arena trainer coach   purity 1.00   NPMI 0.33
topic 2: sky wind mist storm forecast rain gale heavens   purity 1.00   NPMI 0.38
topic 3: singer concert tune song piano record album vocalist   purity 1.00   NPMI 0.36
ARI of the dominant LDA topic vs the true dominant topic: 0.892
```

Every topic is pure, and each is described by one theme's words. Topics are unlabelled and come out in arbitrary order; matching them to the truth needs the Hungarian algorithm (`match_topics`), used below.

### Step 3: how many topics?

K is the main knob of LDA. Coherence is the usual guide:

```python
print("K   mean NPMI of the top-8 words   mean purity")
for K in range(2, 9):
    m = LatentDirichletAllocation(K, doc_topic_prior=0.3, topic_word_prior=0.1, learning_method="batch",
                                  max_iter=50, random_state=0).fit(X)
    tw = top_words(m.components_, vocab, 8)
    print(f"{K}   {np.mean([npmi_coherence(w, X, index) for w in tw]):>28.3f}   {np.mean([topic_purity(w) for w in tw]):>11.2f}")
```

```text
K   mean NPMI of the top-8 words   mean purity
2                          0.181          0.69
3                          0.260          0.88
4                          0.358          1.00
5                          0.325          0.93
6                          0.312          0.92
7                          0.354          0.98
8                          0.315          0.94
```

Coherence peaks at K = 4, the true number of topics, and K = 4 is also the only value where every topic is pure. K = 7 comes close because splitting a theme into two sub-themes can stay coherent; the curve is a guide, not an oracle. Below the truth (K = 2, 3) topics merge two themes and both scores drop.

### Step 4: LDA from scratch with a Gibbs sampler

`GibbsLDA` stores the topic of every token and the three count tables, and each sweep applies the conditional above to every token: subtract the token from the counts, compute the K weights, sample, add it back. It takes a few seconds for 7,000 tokens.

```python
docs_ids = [[index[w] for w in cv.build_analyzer()(d) if w in index] for d in docs]
gibbs = GibbsLDA(n_topics=4, alpha=0.3, beta=0.1, seed=0).fit(docs_ids, len(vocab), sweeps=100)
trace = gibbs.log_likelihood_trace
print("log p(w | z) after sweeps 0, 1, 5, 20, 100:", [round(trace[i]) for i in (0, 1, 5, 20, 100)])
for k, words in enumerate(top_words(gibbs.phi, vocab, 8)):
    print(f"topic {k}: {' '.join(words)}   purity {topic_purity(words):.2f}")
print("ARI of the dominant Gibbs topic vs the true dominant topic:", round(adjusted_rand_score(dominant, gibbs.theta.argmax(1)), 3))
```

```text
log p(w | z) after sweeps 0, 1, 5, 20, 100: [-33618, -33118, -27876, -23537, -23550]
topic 0: squad game athlete prize match trainer arena trophy   purity 1.00
topic 1: sky wind mist storm forecast heavens gale rain   purity 1.00
topic 2: singer concert tune piano song album record group   purity 1.00
topic 3: chef pan cake meal bread cook pastry pot   purity 1.00
ARI of the dominant Gibbs topic vs the true dominant topic: 0.881
```

The log-likelihood climbs from about −33,600 to about −23,500 within 20 sweeps and then fluctuates in a narrow band (sweep 20 and sweep 100 differ by a few tens): the sampler has reached the region of good topic assignments. The topics are the same four themes, found in a different order and with no use of scikit-learn.

### Step 5: embed, reduce, cluster

For the embedding step we need a model whose vectors reflect topics. We use the encoder pretrained by masked-language modelling in [12.3](../03-encoder-models-bert/README.md) (the same 1,500-step recipe, about 25 seconds), mean-pool each sentence, average the sentences of a document and renormalise.

```python
import torch
from contrastive_embed import (BertConfig, Encoder, MaskedLM, SentenceEncoder, WordVocab, encode_all, make_pairs,
                               train_contrastive, train_mlm)
from toy_topics import corpus as toy_sentences

vocab_tok = WordVocab()
SPECIAL = [0, 1, 2, 3, 4]
cfg = BertConfig(vocab_size=len(vocab_tok), max_len=12, d_model=64, n_heads=4, n_layers=2)
sents, _ = toy_sentences(4000, seed=0)
pre_ids = torch.tensor([vocab_tok.encode(s, 12) for s in sents])
torch.manual_seed(0)
mlm = MaskedLM(cfg)
train_mlm(mlm, pre_ids, vocab_tok.mask, SPECIAL, steps=1500, batch=64, lr=2e-3)
mlm_embedder = SentenceEncoder(mlm.encoder)

E = embed_documents(mlm_embedder, vocab_tok, docs)
print("document embeddings:", E.shape, "unit length:", np.allclose(np.linalg.norm(E, axis=1), 1, atol=1e-5))
```

```text
document embeddings: (240, 64) unit length: True
```

Now reduce with PCA (BERTopic uses UMAP, which this book's environment does not include; see "Use it") and cluster, first with k-means (K given) and then with HDBSCAN, which finds the number of clusters itself and may label documents as noise (−1).

```python
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA

Z = PCA(n_components=5, random_state=0).fit_transform(E)
km = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(Z)
hdb = HDBSCAN(min_cluster_size=10, copy=True).fit_predict(Z)
print("k-means          ARI vs dominant topic:", round(adjusted_rand_score(dominant, km), 3), " cluster sizes", np.bincount(km).tolist())
print("HDBSCAN (10)     ARI vs dominant topic:", round(adjusted_rand_score(dominant, hdb), 3),
      " clusters", sorted(set(hdb.tolist()) - {-1}), f" noise {np.mean(hdb == -1):.0%}")
```

```text
k-means          ARI vs dominant topic: 0.781  cluster sizes [62, 52, 57, 69]
HDBSCAN (10)     ARI vs dominant topic: 0.509  clusters [0, 1, 2, 3]  noise 29%
```

The embedding pipeline finds the four groups but is less accurate than LDA on this corpus (compare ARI 0.88 and 0.89 for the topic models in steps 2 and 4), and HDBSCAN labels many documents as noise. The reason is the mixed documents: a document that is half food and half sport sits *between* the food and sport clusters, and a density-based method sees a bridge, not a gap. Step 8 measures this directly.

The choice of embedding model matters just as much. A sentence embedder trained as in [12.5](../05-training-embedding-models/README.md) (100 steps here, to save time) was taught to tell individual paraphrase pairs apart; it was never asked to put sentences about the same subject together:

```python
pairs = make_pairs(1000, seed=0)
a_ids, b_ids, _ = encode_all(pairs, vocab_tok)
torch.manual_seed(0)
paraphrase_embedder = SentenceEncoder(Encoder(cfg))
train_contrastive(paraphrase_embedder, a_ids, b_ids, steps=100, batch=64)
E2 = embed_documents(paraphrase_embedder, vocab_tok, docs)
km2 = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(PCA(n_components=5, random_state=0).fit_transform(E2))
print("k-means on the 12.5 paraphrase embedder  ARI:", round(adjusted_rand_score(dominant, km2), 3), " (MLM encoder:", round(adjusted_rand_score(dominant, km), 3), ")")
```

```text
k-means on the 12.5 paraphrase embedder  ARI: 0.649  (MLM encoder: 0.781 )
```

Real sentence-embedding models are trained on far broader data (question and answer pairs, entailment, titles and abstracts) and so encode topical similarity as well. The lesson transfers: clustering inherits whatever the embedding model considers similar.

### Step 6: c-TF-IDF

Take the k-means clusters, put the documents of each cluster together, and count words. We count *all* words, including `the`, to see what the weighting does.

```python
cv_all = CountVectorizer()
X_all = cv_all.fit_transform(docs)
vocab_all = np.array(cv_all.get_feature_names_out())
col = {w: i for i, w in enumerate(vocab_all)}

counts = class_counts(X_all, km)
weights = ctfidf(counts)
print("most frequent words per cluster (plain term frequency):")
for c, w in enumerate(top_words(counts, vocab_all, 6)):
    print(f"  cluster {c}: {' '.join(w)}")
print("highest c-TF-IDF words per cluster:")
for c, w in enumerate(top_words(weights, vocab_all, 6)):
    print(f"  cluster {c}: {' '.join(w)}")

A = counts.sum(1).mean()
print(f"A = {A:.0f} words per cluster on average")
for word in ["the", "near", "pan", "squad"]:
    f = counts[:, col[word]].sum()
    print(f"{word:>6}: counts per cluster {counts[:, col[word]].astype(int).tolist()}, f_t = {int(f)}, multiplier log(1 + A/f_t) = {np.log1p(A / f):.3f}")
```

```text
most frequent words per cluster (plain term frequency):
  cluster 0: the and with near chef pan
  cluster 1: the and near with singer tune
  cluster 2: the and near with mist sky
  cluster 3: the and near with squad game
highest c-TF-IDF words per cluster:
  cluster 0: the and chef pan cake meal
  cluster 1: the and tune singer song record
  cluster 2: the and mist sky storm wind
  cluster 3: the and squad game arena trophy
A = 3280 words per cluster on average
   the: counts per cluster [992, 832, 912, 1104], f_t = 3840, multiplier log(1 + A/f_t) = 0.617
  near: counts per cluster [68, 81, 88, 89], f_t = 326, multiplier log(1 + A/f_t) = 2.403
   pan: counts per cluster [66, 6, 9, 7], f_t = 88, multiplier log(1 + A/f_t) = 3.645
 squad: counts per cluster [7, 4, 14, 78], f_t = 103, multiplier log(1 + A/f_t) = 3.492
```

The weighting does what the formula says, within limits. `near` and `with`, used about equally by all clusters, have a multiplier of 2.4 against 3.6 for `pan`, which one cluster uses almost alone (66 of 88 occurrences). In cluster 0 the weighted score of `pan` is about 66 × 3.6 = 240 and that of `near` about 68 × 2.4 = 163, so `pan` outranks `near`, and `with` and `near` leave the top six. What it does *not* do is remove the most frequent words: `the` and `and` have the smallest multiplier (0.617 for `the`), but their raw counts are so large that they still rank first. That is why the pipeline removes stop words before counting (and why BERTopic lets you pass its own `CountVectorizer`). With `stop_words=STOP_WORDS`, as in step 2, the top words are the topic words alone. The multiplier is easy to check by hand: `the` has f_t = 3,840 and A = 3,280, so log(1 + 3280/3840) = log(1.854) = 0.617.

### Step 7: matching the two kinds of topic

Do the Gibbs topics, the scikit-learn topics and the cluster descriptions agree? Compare topic-word distributions by cosine similarity and match them with the Hungarian algorithm:

```python
def cosine_table(P, Q):
    P = P / np.linalg.norm(P, axis=1, keepdims=True)
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    return P @ Q.T

sim = cosine_table(gibbs.phi, lda.components_)
match = match_topics(sim)
print("Gibbs topic -> sklearn topic:", match.tolist(), " cosine of each matched pair:", sim[np.arange(4), match].round(4).tolist())
# Describe the clusters on the same vocabulary as LDA, to compare with the same measure.
w_lda_vocab = ctfidf(class_counts(X, km))
sim2 = cosine_table(w_lda_vocab, lda.components_)
print("k-means cluster -> sklearn topic:", match_topics(sim2).tolist(), " cosines:", sim2[np.arange(4), match_topics(sim2)].round(3).tolist())
```

```text
Gibbs topic -> sklearn topic: [1, 2, 3, 0]  cosine of each matched pair: [0.9997, 0.9998, 0.9998, 0.9999]
k-means cluster -> sklearn topic: [0, 3, 2, 1]  cosines: [0.96, 0.981, 0.963, 0.953]
```

Different algorithms, different inputs, and the same four word distributions: this is the sign that the structure in the corpus is real and not an artefact of one method.

### Step 8: mixtures versus hard clusters

The final experiment uses the corpus generator's α: small α gives nearly pure documents, large α gives mixtures. For each α we generate 240 documents, fit LDA (K = 4), embed and cluster with k-means, and score both against the dominant topic.

```python
print(" alpha  main-topic share   LDA ARI   embed+k-means ARI")
for alpha in [0.02, 0.1, 0.3, 1.0]:
    c = make_corpus(alpha=alpha, seed=0)
    dom = dominant_topic(c["theta"])
    Xa = CountVectorizer(stop_words=STOP_WORDS).fit_transform(c["docs"])
    ldaa = LatentDirichletAllocation(4, doc_topic_prior=0.3, topic_word_prior=0.1, learning_method="batch",
                                     max_iter=50, random_state=0).fit(Xa)
    Za = PCA(n_components=5, random_state=0).fit_transform(embed_documents(mlm_embedder, vocab_tok, c["docs"]))
    kma = KMeans(4, n_init=10, random_state=0).fit_predict(Za)
    share = np.array(c["theta"]).max(1).mean()
    print(f"{alpha:>6}  {share:>15.2f}   {adjusted_rand_score(dom, ldaa.transform(Xa).argmax(1)):>7.3f}   {adjusted_rand_score(dom, kma):>17.3f}")
```

```text
 alpha  main-topic share   LDA ARI   embed+k-means ARI
  0.02             0.97     0.989               0.978
   0.1             0.88     0.934               0.945
   0.3             0.73     0.892               0.781
   1.0             0.58     0.608               0.614
```

Neither method wins everywhere. On almost-pure documents both are nearly perfect. At moderate mixing (α = 0.3, as in our bundled corpus) LDA is clearly ahead (0.89 against 0.78): it models each document as a mixture and uses every word, while one vector per document that is half food and half sport goes to a single cluster. At α = 1 the main topic holds only 58% of a document on average, the "dominant topic" reference is itself shaky, and both methods land near 0.6. HDBSCAN, as step 5 showed, suffers most from mixed documents, because they bridge the clusters. If your documents are really about one thing each (a support ticket about one product), embeddings plus clustering are simple and strong. If each document spans several themes (a long report, a conversation), use a mixture model, or split the documents into paragraphs or sentences before clustering, as BERTopic users often do.

### Step 9: better keywords with embeddings and MMR

We take the k-means clusters of Step 5 and the stop-word-free counts of Step 2. For each cluster the 30 highest c-TF-IDF words form the candidate list, and the four most representative documents give the topic embedding. For the word vectors we use the paraphrase embedder of Step 5, because it was trained to treat synonyms as the same, which is the kind of redundancy MMR should remove. We score each list by its topic purity (the share of its words that belong to the most common true topic) and by the number of synonym pairs it contains.

```python
from contrastive_embed import embed
from topic_pipeline import WORD_TOPIC
from topic_representation import (RuleLabeller, centroid, doc_ctfidf, find_topics, keybert_rank, label_prompt, mmr,
                                  representative_docs, synonym_pairs)

counts = class_counts(X, km)
W = ctfidf(counts)
cands = top_words(W, vocab, 30)
reps = representative_docs(doc_ctfidf(X, W, counts), W, km, 4)


def word_vectors(words):
    return embed(paraphrase_embedder, torch.tensor([vocab_tok.encode([w], 12) for w in words])).numpy()


topic_vecs = [centroid(E2[r]) for r in reps]
methods = {
    "c-TF-IDF top 8": lambda k: cands[k][:8],
    "KeyBERT rerank": lambda k: [cands[k][i] for i in keybert_rank(word_vectors(cands[k]), topic_vecs[k], 8)],
}
for lam in [0.7, 0.5, 0.3]:
    methods[f"MMR lambda {lam}"] = lambda k, lam=lam: [cands[k][i] for i in mmr(word_vectors(cands[k]), topic_vecs[k], 8, lam)]
print(f"{'method':16s} mean purity  mean synonym pairs")
shown = {}
for name, f in methods.items():
    lists = [f(k) for k in range(4)]
    shown[name] = lists[0]
    print(f"{name:16s} {np.mean([topic_purity(l) for l in lists]):11.3f}  {np.mean([synonym_pairs(l) for l in lists]):18.2f}")
for name in ["c-TF-IDF top 8", "KeyBERT rerank", "MMR lambda 0.5"]:
    print(f"{name:16s}", " ".join(shown[name]))
```

```text
method           mean purity  mean synonym pairs
c-TF-IDF top 8         1.000                1.75
KeyBERT rerank         0.969                3.25
MMR lambda 0.7         0.969                2.25
MMR lambda 0.5         0.938                1.00
MMR lambda 0.3         0.875                0.00
c-TF-IDF top 8   chef pan cake meal cook broth bread pot
KeyBERT rerank   cake pastry delicious tasty cooks prepares cuts loaf
MMR lambda 0.5   cake delicious bread cooks tasty pastry boils heavens
```

The result is a trade-off, not a free improvement. The plain c-TF-IDF words are already pure here (purity 1.000) but contain synonym pairs such as `cake` and `pastry` (1.75 pairs per topic on average). Reranking by embedding similarity alone does not help with this: it picked *more* synonym pairs (3.25) and lost a little purity, because a word and its synonym have the same vector and therefore the same similarity to the topic, so they rise or fall together. MMR is the tool that targets redundancy: at λ = 0.7 the pairs fall to 2.25, at 0.5 to 1.0 and at 0.3 to none, but each step down in λ brings in words from other topics (`heavens` in the food list) and purity falls to 0.875. The right λ depends on how much repetition you can stand compared with how much drift; around 0.5 to 0.7 is a typical starting point, and the lists should be read, not trusted.

A known weakness of embedding-based reranking is that it trusts the embedding model. We add a rare in-domain abbreviation, `bpm`, to every document of the music cluster (two short sentences each); it is not in the embedder's vocabulary, so the embedder sees an unknown token.

```python
music = int(np.argmax([sum(w in WORD_TOPIC and WORD_TOPIC[w] == "music" for w in top_words(W, vocab, 8)[k]) for k in range(4)]))
docs_b = [d + " the bpm rises. the bpm falls." if km[i] == music else d for i, d in enumerate(docs)]
cv_b = CountVectorizer(stop_words=STOP_WORDS)
X_b = cv_b.fit_transform(docs_b)
vocab_b = np.array(cv_b.get_feature_names_out())
counts_b = class_counts(X_b, km)
cand_b = top_words(ctfidf(counts_b), vocab_b, 30)[music]
kb_rank = [cand_b[i] for i in keybert_rank(word_vectors(cand_b), topic_vecs[music], 30)]
print("bpm occurs in", int((np.asarray(X_b[:, list(vocab_b).index("bpm")].todense()).ravel() > 0).sum()), "documents")
print("rank of bpm among the 30 candidates: c-TF-IDF", cand_b.index("bpm") + 1, " KeyBERT", kb_rank.index("bpm") + 1)
```

```text
bpm occurs in 52 documents
rank of bpm among the 30 candidates: c-TF-IDF 1  KeyBERT 19
```

Counting by c-TF-IDF puts `bpm` first, a rare but informative marker of the music cluster. After the embedding rerank it is 19th of 30, because an unknown word has an uninformative vector far from the topic embedding. So an embedding-based representation can drop the very abbreviations, product codes and names that are the most telling, if the embedding model has never seen them. Real tokenizers split an unknown abbreviation into pieces and give it some vector, which softens but does not remove the problem. A common remedy is to show both views, c-TF-IDF keywords and the reranked ones, as BERTopic does by keeping several representations per topic.

### Step 10: a label for each topic

The last representation is a short name. `label_prompt` fills the [DOCUMENTS] and [KEYWORDS] slots of a prompt with the topic's four most representative documents and its keywords; a language model would return `topic: <label>`. We use `RuleLabeller`, a deterministic stand-in that answers with the true topic name its keywords vote for and counts its calls (as the fake model of [13.1](../../13-llm-and-agent-engineering/01-prompting/README.md) does), so the run is repeatable.

```python
labeller = RuleLabeller()
mmr_words = [[cands[k][i] for i in mmr(word_vectors(cands[k]), topic_vecs[k], 8, 0.7)] for k in range(4)]
prompt = label_prompt([docs[i] for i in reps[0]][:2], mmr_words[0])
print(prompt)
print()
labels = [labeller(label_prompt([docs[i] for i in reps[k]], mmr_words[k])) for k in range(4)]
for k in range(4):
    print(f"topic {k}: keywords {' '.join(cands[k][:4])} | MMR {' '.join(mmr_words[k][:4])} | {labels[k]}")
print(f"language-model calls: {labeller.calls} for {len(docs)} documents")

topic_embs = np.stack([centroid(E[km == k]) for k in range(4)])
for term in ["soup", "stadium", "gloomy", "singer"]:
    vec = embed(mlm_embedder, torch.tensor([vocab_tok.encode([term], 12)])).numpy()[0]
    k, s = find_topics(vec, topic_embs, 1)[0]
    print(f"find_topics({term!r}) -> topic {k} ({labels[k]}), cosine {s:.3f}")
```

```text
I have a topic that contains the following documents:
[DOCUMENTS]
- the soup and the pastry eats today. the tasty chef boils the pot. the bread and the meal cuts. the soup slices near the hot loaf. the cook s
- the tasty pan cuts the pastry. the delicious bread cooks the soup often. the cook and the meal eats again. the pastry cuts near the crisp pa
The topic is described by the following keywords: [KEYWORDS]
cake, delicious, pastry, tasty, cooks, cuts, boils, loaf
Based on the information above, extract a short topic label in the following format:
topic: <label>

topic 0: keywords chef pan cake meal | MMR cake delicious pastry tasty | topic: food
topic 1: keywords tune song record singer | MMR tune vocalist noisy chants | topic: music
topic 2: keywords mist sky storm wind | MMR sky damp coach forecast | topic: weather
topic 3: keywords squad game arena trophy | MMR stadium match fast arena | topic: sport
language-model calls: 4 for 240 documents
find_topics('soup') -> topic 0 (topic: food), cosine 0.810
find_topics('stadium') -> topic 3 (topic: sport), cosine 0.861
find_topics('gloomy') -> topic 3 (topic: sport), cosine 0.440
find_topics('singer') -> topic 1 (topic: music), cosine 0.816
```

`find_topics` sends each search term to the nearest topic. The first, second and fourth terms land in the right topic with cosines near 0.8 or above; `gloomy` is sent to sport at a cosine of only 0.44, a mistake, and the low score is the warning sign. A single word is also unlike the sentences the embedder was trained on, which is one reason to search with phrases and to check the best score before trusting the topic.

The prompt is the whole interface, so it can be tested, versioned and shown to a reviewer. The cost is one call per topic: four here, whatever the number of documents. A real model also writes labels that are more descriptive than a vote, and may hallucinate, so check them against the keywords and documents shown next to them.

## Use it

The pieces of the pipeline are standard libraries. Our `ctfidf` is the same formula as the BERTopic paper's; the BERTopic package wires embedding, UMAP, HDBSCAN and c-TF-IDF together (optional, downloads an embedding model and needs `umap-learn` and `bertopic`, so it does not run in the book):

```python
# no-run
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from umap import UMAP

embedder = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = embedder.encode(docs, show_progress_bar=False)

umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=42)
hdbscan_model = HDBSCAN(min_cluster_size=15, metric="euclidean", cluster_selection_method="eom")
topic_model = BERTopic(embedding_model=embedder, umap_model=umap_model, hdbscan_model=hdbscan_model)
topics, probs = topic_model.fit_transform(docs, embeddings)
print(topic_model.get_topic_info().head())        # topic -1 collects the outliers
```

Our version replaced the three pieces as follows: the embedder by the encoder we trained, UMAP by PCA, and HDBSCAN by scikit-learn's own `HDBSCAN` or k-means. For a quick check of any pipeline, scikit-learn's `LatentDirichletAllocation` (step 2) is the standard LDA, and our sampler agrees with it (step 7). The two are different algorithms: scikit-learn uses variational Bayes (batch, as here, or the online variant of [Hoffman et al. 2010](#references)), which is fast and deterministic given a seed, while Gibbs sampling is simple to write and converges to the exact posterior in the limit.

The embedding model also decides how good the clusters are. A model trained for retrieval or inference can score well on search and badly on grouping by topic; [12.5, Step 9](../05-training-embedding-models/README.md) shows this on a miniature four-task benchmark, so pick the model by its clustering results, not by its average.

In BERTopic the same three representations are plug-ins, combined by passing a dictionary. The call below downloads models and, for the last entry, needs an API, so it does not run in the book:

```python
# no-run
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance, TextGeneration
from transformers import pipeline

generator = pipeline("text2text-generation", model="google/flan-t5-base")
representation_model = {
    "Main": KeyBERTInspired(),                        # rerank the c-TF-IDF words by embedding similarity
    "Diverse": MaximalMarginalRelevance(diversity=0.3),
    "Label": TextGeneration(generator, prompt="I have a topic described by [KEYWORDS]; documents: [DOCUMENTS]. Label:"),
}
topic_model = BERTopic(representation_model=representation_model)
topics, probs = topic_model.fit_transform(docs, embeddings)
print(topic_model.get_topic(0, full=True))            # every representation of topic 0
topic_model.find_topics("soup", top_n=2)              # topic search: the topics closest to a term
```

## Common mistakes

- **Leaving stop words in an LDA run.** Function words are frequent in every document and form their own meaningless topic. (c-TF-IDF down-weights them but, as step 6 shows, still ranks them first, so remove them there too.)
- **Reading topic indexes as meaning.** Topic 2 in one run is topic 0 in another. Compare topics by their words, and match them before comparing anything else.
- **Choosing K by perplexity alone.** Held-out likelihood tends to keep improving with K, while humans find the topics less useful. Look at coherence and, above all, read the topics.
- **Trusting the cluster count of HDBSCAN.** It depends on `min_cluster_size` and on the reduction step. Plot the clusters (UMAP or t-SNE in two dimensions) and read some documents of each.
- **Forcing every document into a cluster.** Outlier documents (label −1) are information: they are the documents that do not fit. Reassigning them to the nearest cluster hides this; if you must assign them, keep a flag.
- **Using an embedding model that was not trained for topical similarity.** Step 5 shows clustering following the embedder's notion of similarity. Check nearest neighbours of a few documents before clustering.

## Summary

- LDA: each topic is a distribution over words, each document a mixture of topics. Collapsed Gibbs sampling resamples every token's topic with probability proportional to (n_dk + α)(n_kw + β)/(n_k + Vβ); our implementation recovers the same four themes as scikit-learn's variational LDA.
- BERTopic-style pipeline: embed documents, reduce dimension, cluster, then describe each cluster by c-TF-IDF, W = tf · log(1 + A/f). The weighting needs only the cluster assignment, so every stage can be swapped.
- c-TF-IDF down-weights words that every cluster uses (`near`, `with`), which plain term frequency does not; it does not remove the most frequent ones (`the`), so a stop-word list is still needed.
- Evaluate with coherence (NPMI) when you have no labels and with purity or ARI when you do; coherence helps choose K but does not replace reading the topics.
- Hard clusters are accurate when documents are about one thing; mixtures of topics favour LDA or splitting documents into smaller units. The embedding model decides what "similar" means.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K., Harshman, R. (1990). Indexing by latent semantic analysis. *Journal of the American Society for Information Science*, 41(6), 391-407.
- Hofmann, T. (1999). Probabilistic latent semantic indexing. *SIGIR 1999*. https://doi.org/10.1145/312624.312649
- Blei, D. M., Ng, A. Y., Jordan, M. I. (2003). Latent Dirichlet allocation. *Journal of Machine Learning Research*, 3, 993-1022. https://jmlr.org/papers/v3/blei03a.html
- Griffiths, T. L., Steyvers, M. (2004). Finding scientific topics. *PNAS*, 101 (suppl. 1), 5228-5235. https://doi.org/10.1073/pnas.0307752101
- Hoffman, M., Bach, F., Blei, D. (2010). Online learning for latent Dirichlet allocation. *NeurIPS 2010*.
- Bouma, G. (2009). Normalized (pointwise) mutual information in collocation extraction. *GSCL 2009*.
- Grootendorst, M. (2022). BERTopic: neural topic modeling with a class-based TF-IDF procedure. https://arxiv.org/abs/2203.05794
- Campello, R. J. G. B., Moulavi, D., Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*. https://doi.org/10.1007/978-3-642-37456-2_14
- Carbonell, J., Goldstein, J. (1998). The use of MMR, diversity-based reranking for reordering documents and producing summaries. *SIGIR 1998*.
- Alammar, J., Grootendorst, M. (2024). *Hands-On Large Language Models*. O'Reilly. Chapter 5.
